import asyncio
from types import SimpleNamespace as NS

import pytest

from verifiers.v1.harnesses.orbit.harness import (
    SOURCE,
    OrbitHarness,
    OrbitHarnessConfig,
)
from verifiers.v1.utils.loaders import load_harness

P = {"__name__": "orbit_test"}
exec(compile(SOURCE, "orbit.py", "exec"), P)


def test_plugin():
    assert isinstance(load_harness(OrbitHarnessConfig(id="orbit")), OrbitHarness)


def test_publish(tmp_path):
    def write(name, text):
        return P["publish"](name, text, seconds=3, root=tmp_path, run=True)

    assert "exit=0\nok" in write("solve.py", "print('ok')")
    with pytest.raises(SyntaxError):
        write("solve.py", "print(")
    assert (tmp_path / "solve.py").read_text() == "print('ok')"
    with pytest.raises(ValueError):
        write("../elsewhere.py", "1")


def test_timeout_and_nonzero():
    assert "timed out" in P["execute"](["sleep", "1"], 0.1)
    assert "exit=2" in P["execute"](["bash", "-c", "exit 2"], 3)


def test_tool_feedback(monkeypatch):
    monkeypatch.setenv("ORBIT_SECONDS", "30")
    call = NS(id="a", function=NS(name="bash", arguments='{"command":"echo ok"}'))
    replies = iter([[call], [call], []])

    async def complete(messages):
        reply = NS(
            tool_calls=next(replies), model_dump=lambda **kw: {"role": "assistant"}
        )
        return NS(choices=[NS(message=reply)]), messages

    dialogue = [dict(role="user", content="Write /app/submissions/model.md")]
    compactor = NS(complete=complete, tools=[], reached=lambda *a: False)
    asyncio.run(
        P["orbit_loop"](
            NS(tool_interception_url=None), compactor, dialogue, {}, {}, None
        )
    )
    assert "model.md" in dialogue[2]["content"]
    assert "Identical action" in dialogue[4]["content"]
    assert len(compactor.tools) == 2


def test_review_and_staleness():
    review = P["Review"]()
    params = {
        "rules": ["capacity"],
        "code": "check('capacity', 2 <= 3, 2); objective(2)",
    }
    assert "review:checked" in review.run(params, 5)
    assert "review=checked" in review.feedback({}, {"solve_log.md": 1})
    assert "review=stale" in review.feedback({}, {"output.csv": 1})
    assert "review:checked" in review.run({}, 5)
    assert "review:issues" in review.run(
        dict(params, rules=["capacity", "coverage"]), 5
    )
    assert "review:issues" in review.run(
        dict(params, code="check('capacity',False,9); objective(9)"), 5
    )


def test_review_rejects_missing_or_invalid_evidence():
    review = P["Review"]()
    with pytest.raises(ValueError):
        review.run({}, 5)
    for code in ["objective(float('nan'))", "raise RuntimeError('bad')", "pass"]:
        review.run({"rules": ["A"], "code": code}, 5)
        assert review.status != "checked"


def test_pipeline_joins_before_next_action(monkeypatch):
    import threading

    release = threading.Event()

    def action(*args):
        assert release.wait(2)
        return "previous-status"

    monkeypatch.setitem(P, "action", action)

    async def test():
        pipeline = P["Pipeline"]()
        assert "running" in await pipeline.run({}, 1, grace=0)
        with pytest.raises(RuntimeError):
            await pipeline.run({}, 1, grace=0)
        release.set()
        assert "previous-status" in await pipeline.join()
        assert await pipeline.join() == ""
        assert await pipeline.run({}, 1) == "previous-status"

    asyncio.run(test())


def test_overlap_routes():
    def shell(command):
        return P["can_overlap"]("bash", {"command": command})

    assert shell("python3 submissions/solve.py > trial.log")
    assert shell("cd /app && python -u /app/submissions/solve_step2.py")
    assert not shell("cat submissions/solve.py")
    assert not shell("python /tmp/solve_debug.py")

    async def test():
        pipe = P["Pipeline"]()
        await pipe.run({"command": "echo done"}, 2, 0, name="bash")
        assert "exit=0\ndone" in await pipe.join()

    asyncio.run(test())
