"""Orbit's container loop. The launch bundle supplies the wire and compaction helpers."""

import asyncio
import json
import os
import re
import signal
import subprocess
import tempfile
import time
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from verifiers.v1.harnesses.orbit.review import REVIEW, Review
    from verifiers.v1.harnesses.utils.compaction import (
        bound_tool_message,
        compactable,
        estimated_tokens,
        is_context_overflow,
    )
    from verifiers.v1.harnesses.utils.core import (
        APIStatusError,
        gate_tool_call,
        run_edit,
    )


PUBLISH = {
    "type": "function",
    "function": {
        "name": "publish",
        "description": "Atomically write a complete file under /app/submissions. Python is syntax checked. Set run=true to execute the saved Python script from /app.",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "content": {"type": "string"},
                "run": {"type": "boolean"},
            },
            "required": ["path", "content"],
            "additionalProperties": False,
        },
    },
}


def execute(argv, seconds, stdin_data=None):
    with tempfile.TemporaryFile() as output, tempfile.TemporaryFile() as payload:
        if stdin_data is not None:
            payload.write(stdin_data)
            payload.seek(0)
        with subprocess.Popen(
            argv,
            stdin=payload if stdin_data is not None else subprocess.DEVNULL,
            stdout=output,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        ) as proc:
            try:
                status = f"exit={proc.wait(timeout=max(0.1, min(600, seconds)))}"
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                proc.wait()
                status = "command timed out"
        size = output.seek(0, 2)
        output.seek(0)
        data = output.read(24000)
        if size > 24000:
            output.seek(-12000, 2)
            data = data[:12000] + b"\n[output clipped]\n" + output.read(12000)
        return status + "\n" + data.decode(errors="replace")


def publish(path, content, run=False, *, seconds, root=Path("/app/submissions")):
    target = Path(path)
    if not target.is_absolute():
        target = root / target
    if target.parent.resolve() != root or target.is_symlink():
        raise ValueError("Use a filename directly under /app/submissions")
    if not isinstance(content, str) or not isinstance(run, bool):
        raise TypeError("Expected string content and a boolean run flag")
    if target.suffix == ".py":
        compile(content, str(target), "exec")
    elif run:
        raise ValueError("Only Python scripts can be run")
    root.mkdir(exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=root, delete=False) as tmp:
        staged = Path(tmp.name)
        try:
            tmp.write(content.encode())
            tmp.close()
            staged.replace(target)
        finally:
            staged.unlink(missing_ok=True)
    if run:
        return execute(["python", str(target)], seconds)
    return f"saved {target.name}"


def artifacts(root):
    files = {}
    try:
        for p in root.iterdir():
            if not p.is_symlink() and p.is_file():
                st = p.stat()
                files[p.name] = (st.st_size, st.st_mtime_ns)
    except OSError:
        pass
    return files


def action(name, params, seconds):
    if name == "publish":
        return publish(
            params["path"], params["content"], params.get("run", False), seconds=seconds
        )
    if name == "bash":
        return execute(["bash", "-c", params["command"]], seconds)
    if name == "edit":
        return run_edit(params["path"], params["old_str"], params["new_str"])
    return f"unknown tool {name}"


def can_overlap(name, params):
    if name == "publish":
        return params.get("run") is True
    if name != "bash":
        return False
    return bool(
        re.search(
            r"(?:^|[;&\s])python3?\s+(?:-u\s+)?(?:/app/|\./)?(?:submissions/)?solve[\w-]*\.py(?:\s|$|[;|>])",
            params.get("command", ""),
        )
    )


class Pipeline:
    """Only overlap model decoding with one in-flight solver operation."""

    def __init__(self):
        self.job = None
        self.sent = None

    async def run(self, params, seconds, grace=5.0, *, name="publish"):
        if self.job is not None:
            raise RuntimeError("Previous command must be joined")

        async def work():
            try:
                result = await asyncio.to_thread(action, name, params, seconds)
            except (
                ValueError,
                KeyError,
                SyntaxError,
                TypeError,
                OSError,
                RecursionError,
            ) as exc:
                result = f"error: {type(exc).__name__}: {exc}"
            return result, time.monotonic()

        self.job = asyncio.create_task(work())
        done, _ = await asyncio.wait([self.job], timeout=grace)
        if done:
            result, _ = self.job.result()
            self.job = None
            return result
        self.sent = time.monotonic()
        return (
            "[Pipeline] running. Prepare review code now. Your next tool will wait for the script, "
            "then execute and return both results. Do not poll, rerun, or finish yet."
        )

    async def join(self):
        if self.job is None:
            return ""
        start = time.monotonic()
        output, finish = await self.job
        self.job = None
        overlap = max(0, min(start, finish) - self.sent)
        wait = max(0, finish - start)
        if len(output) > 4000:
            output = output[:1000] + "\n[clipped]\n" + output[-3000:]
        return f"[Pipeline] overlap={overlap:.1f}s wait={wait:.1f}s previous command:\n{output}\n[Current tool]\n"


async def orbit_loop(args, compactor, messages, dispatch, servers, tool_client):
    end = time.monotonic() + float(os.environ.pop("ORBIT_SECONDS"))
    compactor.tools.extend([PUBLISH, REVIEW])
    review_state = Review()
    pipeline = Pipeline()
    root = Path("/app/submissions")
    current = next(
        (m["content"] for m in reversed(messages) if m["role"] == "user"), ""
    )
    wanted = set(re.findall(r"/app/submissions/([\w.-]+\.[a-zA-Z0-9]+)", str(current)))
    previous = None
    files = artifacts(root)
    while True:
        try:
            completion, messages = await compactor.complete(messages)
        except APIStatusError as error:
            if (
                compactor.enabled and compactor.threshold is not None
            ) or not is_context_overflow(error):
                raise
            return
        reply = completion.choices[0].message
        messages.append(reply.model_dump(exclude_none=True))
        if not reply.tool_calls:
            await pipeline.join()
            return
        tokens = 0
        for call in reply.tool_calls:
            if args.tool_interception_url:
                decision = await gate_tool_call(
                    tool_client, args.tool_interception_url, args.api_key, call
                )
                if decision["action"] == "deny":
                    denied = bound_tool_message(decision["message"])
                    messages.append(denied)
                    tokens += estimated_tokens(str(denied.get("content", "")))
                    continue
            prior = await pipeline.join()
            start = time.monotonic()
            name = call.function.name
            try:
                params = json.loads(call.function.arguments or "{}")
                if not isinstance(params, dict):
                    raise ValueError("Provide a JSON object")
                if can_overlap(name, params):
                    result = await pipeline.run(params, end - start - 8, name=name)
                elif name == "review":
                    result = await asyncio.to_thread(
                        review_state.run, params, end - start - 8
                    )
                else:
                    result = await asyncio.to_thread(
                        action, name, params, end - start - 8
                    )
            except (
                ValueError,
                KeyError,
                SyntaxError,
                TypeError,
                OSError,
                RecursionError,
            ) as exc:
                result = f"error: {type(exc).__name__}: {exc}"
            after = artifacts(root)
            changed = sorted(k for k in after if after[k] != files.get(k))
            missing = sorted(k for k in wanted if not after.get(k, (0,))[0])
            key = (name, call.function.arguments, result)
            now = time.monotonic()
            state = f"[Orbit] tool={now - start:.1f}s remaining~{max(0, int(end - now))}s changed={changed[:12]} missing={missing[:12]}"
            state += review_state.feedback(files, after)
            if previous == key and after == files:
                state += " Identical action and result. Diagnose or change approach."
            previous, files = key, after
            msg = bound_tool_message(
                dict(
                    role="tool",
                    tool_call_id=call.id,
                    name=name,
                    content=state + "\n" + prior + result,
                )
            )
            messages.append(msg)
            tokens += estimated_tokens(str(msg["content"]))
        if compactor.reached(completion, tokens) and compactable(messages):
            messages = await compactor.compact(messages)
