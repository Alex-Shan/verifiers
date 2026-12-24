import time
from typing import Literal

from verifiers.v1.clients import ModelContext
from verifiers.v1.configs.harness import HarnessConfig
from verifiers.v1.harness import Harness
from verifiers.v1.harnesses.orbit import program, review
from verifiers.v1.harnesses.utils import compaction, core, mcp
from verifiers.v1.harnesses.utils.launch import (
    CHAT_PROGRAM,
    CompactionConfig,
    bundle_program,
    compaction_args,
    launch_chat_program,
)
from verifiers.v1.runtimes import ProgramResult, Runtime
from verifiers.v1.task import TaskData
from verifiers.v1.trace import Trace
from verifiers.v1.utils import network

SOURCE = bundle_program(
    CHAT_PROGRAM + 'if __name__ == "__main__":\n    asyncio.run(main(orbit_loop))\n',
    network,
    mcp,
    compaction,
    core,
    review,
    program,
)
GUIDE = """You are Orbit, an operations research agent. Use only public inputs allowed by the task.
Read the current specification and data with bash. Identify the decision indices, objective direction,
units, and binding constraints. Write the requested model first. Prefer compact formulations.
Use publish for whole files, optionally running a Python submission immediately, and edit for small fixes.
Map each public rule to a model constraint, including indexing boundaries, units and prior commitments.
Before implementing the solver, call review with prepare=true, rules and a concise executable checker.
Derive this checker directly from public requirements, before making solver-specific simplifications.
Enumerate the full index domain, including absent decisions and boundary periods. For each family
provide evidence such as count and worst residual. Check both aggregate and subgroup limits.
Then produce a reproducible feasible output early and call review with {} on the saved result.
If the check fails, inspect the public source before deciding whether to fix solver or checker.
Implement checks independently of solve.py. Include schema, coverage, integrality, resource and temporal rules.
After changing a submission rerun review. A checked status covers only the rules you supplied. Independently recompute constraints and objective from
the serialized result and public inputs. File presence and successful exit alone do not verify a solution.
Repair concrete discrepancies before tuning. Record real attempts and checks in the requested log.
Reserve time for submission and future stages. Finish the current stage with a short text reply.
On a new stage inspect changed inputs and respect fixed prior decisions."""


class OrbitHarnessConfig(HarnessConfig):
    dialect: Literal["chat_completions"] = "chat_completions"
    compaction: CompactionConfig | None = CompactionConfig()


class OrbitHarness(Harness[OrbitHarnessConfig]):
    APPENDS_SYSTEM_PROMPT = True
    SUPPORTS_RESUME = True
    SUPPORTS_TOOL_INTERCEPTION = True

    async def setup(self, runtime: Runtime) -> None:
        await runtime.prepare_uv_script(SOURCE, self.config.resolved_env)

    def _launch_system_prompt(self, system: str | None) -> str:
        return "\n\n".join(filter(None, (GUIDE, system)))

    async def launch(
        self,
        ctx: ModelContext,
        trace: Trace,
        runtime: Runtime,
        endpoint: str,
        secret: str,
        mcp_urls: dict[str, str],
        data: TaskData,
        tool_interception_url: str | None = None,
    ) -> ProgramResult:
        system, prompt = self.resolve_prompt(data)
        args = ["--bash", "--edit", *compaction_args(self.config.compaction)]
        if tool_interception_url:
            args.append(f"--tool-interception-url={tool_interception_url}")
        now = time.monotonic()
        deadline = trace.info.setdefault("orbit_deadline", now + data.timeout.agent)
        env = {**self.config.resolved_env, "ORBIT_SECONDS": str(max(0, deadline - now))}
        return await launch_chat_program(
            SOURCE,
            self.config,
            ctx,
            trace,
            runtime,
            endpoint,
            secret,
            mcp_urls,
            self._launch_system_prompt(system),
            prompt,
            extra_args=args,
            env=env,
            activate=False,
        )
