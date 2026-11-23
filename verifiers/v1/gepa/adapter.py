"""The GEPA <-> v1 bridge: run a candidate system prompt over a batch of tasks and score it.

GEPA's adapter protocol (`evaluate`, `make_reflective_dataset`) is synchronous and
`gepa.api.optimize` blocks, but v1 rollouts are async. The runner manages one event loop by
hand: it enters `env.serving()` on that loop and runs the blocking `optimize()` on the main
thread, so each synchronous `evaluate()` drives its batch of rollouts with
`loop.run_until_complete` — the one sync↔async hop. (Mirrors how v0 vf-gepa bridged; no worker
thread, so a Ctrl-C unwinds straight through `optimize()` into the runner's teardown.)
"""

import asyncio
from collections.abc import Awaitable, Callable, Mapping, Sequence
from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from gepa.core.adapter import EvaluationBatch
from pydantic import TypeAdapter
from pydantic_core import to_json, to_jsonable_python

from verifiers.v1.clients import ModelContext
from verifiers.v1.env import Env
from verifiers.v1.episode import Episode
from verifiers.v1.task import Task

Candidate = dict[str, str]
_reflective_row = TypeAdapter(dict[str, Any])


@dataclass
class GEPAAdapter:
    """Bridges GEPA's optimization loop with a native v1 `Env`. `tasks` covers only the
    trainset + valset tasks GEPA was given (not the whole taskset), keyed by `task.data.idx` —
    GEPA's `batch` is a list of those idxs, and injecting the candidate rebuilds each `Task`
    around a `data` row carrying the new `system_prompt`. `loop` is the runner's persistent event
    loop (which holds `env.serving()` open); `evaluate` drives its rollouts on it with
    `run_until_complete`."""

    env: Env
    ctx: ModelContext
    tasks: dict[int, Task]
    loop: asyncio.AbstractEventLoop
    semaphore: AbstractAsyncContextManager[None] | None = None
    on_complete: Callable[[Episode], Awaitable[None]] | None = None
    """Called with each rollout's episode as it finalizes — the runner's persist hook that
    streams episodes to `traces.jsonl`."""
    reflection_columns: list[str] = field(default_factory=list)
    propose_new_texts: Callable[..., Candidate] | None = None
    """Part of GEPA's adapter protocol — its proposer reads this attribute on every reflection
    step. None = use GEPA's default reflection-LM proposer (the AttributeError from leaving it
    undeclared silently disables all mutation proposals)."""

    reflective_dataset_path: Path | None = None
    _reflection_batch: int = field(default=0, init=False)

    def evaluate(
        self,
        batch: list[int],
        candidate: Candidate,
        capture_traces: bool = False,
    ) -> EvaluationBatch[Episode, Episode]:
        """Run `candidate`'s system prompt on the tasks named by `batch` (`Task.idx` values)
        and score them — one episode and one score per batch entry, so the batch stays
        aligned however many traces the env's episode holds. Called synchronously by GEPA on
        the main thread; each batch's rollouts run on the runner's persistent loop via
        `run_until_complete`."""
        return self.loop.run_until_complete(
            self._evaluate(batch, candidate, capture_traces)
        )

    def batch_evaluate(
        self, items: list[tuple[Candidate, list[int]]]
    ) -> list[EvaluationBatch[Episode, Episode]]:
        """Evaluate all proposals in one stage under the shared rollout semaphore."""
        return self.loop.run_until_complete(self._evaluate_many(items))

    async def _evaluate_many(
        self, items: list[tuple[Candidate, list[int]]]
    ) -> list[EvaluationBatch[Episode, Episode]]:
        async with asyncio.TaskGroup() as group:
            jobs = [
                group.create_task(self._evaluate(batch, candidate, True))
                for candidate, batch in items
            ]
        return [job.result() for job in jobs]

    async def _evaluate(
        self, batch: list[int], candidate: Candidate, capture_traces: bool
    ) -> EvaluationBatch[Episode, Episode]:
        episodes = await self._run_batch(batch, candidate.get("system_prompt", ""))
        return EvaluationBatch(
            outputs=episodes,
            scores=[_episode_score(episode) for episode in episodes],
            trajectories=episodes if capture_traces else None,
            num_metric_calls=len(episodes),
        )

    async def _run_batch(self, batch: list[int], system_prompt: str) -> list[Episode]:
        # Inject the candidate as a copy of each base task with its system_prompt overridden
        # (`with_system_prompt` copies rather than reconstructs, so subclass state survives and
        # the shared base task in `self.tasks` is left untouched for the next candidate).
        tasks = [self.tasks[idx].with_system_prompt(system_prompt) for idx in batch]
        slots = [slot for task in tasks for slot in self.env.slots(task)]
        async with asyncio.TaskGroup() as group:
            rollouts = [
                group.create_task(
                    self.env.run_slot(slot, self.ctx, self.semaphore, self.on_complete)
                )
                for slot in slots
            ]
        return [rollout.result() for rollout in rollouts]

    def make_reflective_dataset(
        self,
        candidate: Candidate,  # Required by GEPA's adapter protocol.
        eval_batch: EvaluationBatch[Episode, Episode],
        components_to_update: list[str],
    ) -> Mapping[str, Sequence[Mapping[str, Any]]]:
        """Build the reflective dataset the teacher LM reads to propose a new system prompt,
        from `eval_batch.trajectories` (episodes captured by a prior
        `evaluate(capture_traces=True)` on the same batch) — one record per trace, so a
        multi-agent episode shows the teacher every seat's turn (stamped with its role)."""
        episodes = eval_batch.trajectories or []
        records = []
        for episode in episodes:
            for trace in episode.traces:
                record: dict[str, Any] = {
                    "query": trace.task.data.prompt_text,
                    "completion": [
                        to_jsonable_python(node.message) for node in trace.nodes
                    ],
                    "reward": trace.reward,
                }
                record["agent"] = trace.agent.name
                if trace.has_error:
                    record["error"] = str(trace.last_error)
                if trace.stop_condition:
                    record["stop_condition"] = trace.stop_condition
                for column in self.reflection_columns:
                    if column in trace.info:
                        record[column] = to_jsonable_python(trace.info[column])
                    elif hasattr(trace.task.data, column):
                        record[column] = to_jsonable_python(
                            getattr(trace.task.data, column)
                        )
                records.append(record)
        if (
            self.reflective_dataset_path is not None
            and records
            and components_to_update
        ):
            self._reflection_batch += 1
            with self.reflective_dataset_path.open("ab") as dataset:
                for record in records:
                    row = {**record, "reflection_batch": self._reflection_batch}
                    # Preserve binary node fields before encoding their bytes as JSON.
                    data = _reflective_row.dump_python(row)
                    dataset.write(to_json(data, bytes_mode="base64") + b"\n")
        return {comp: records for comp in components_to_update}


def _episode_score(episode: Episode) -> float:
    """A candidate's score on one episode: the mean reward of the episode's scored
    traces. Seats that recorded no rewards (a reward-less judge) don't dilute the
    signal; a successful episode with no scored traces scores 0."""
    if any(trace.is_dropped for trace in episode.traces):
        raise ValueError("GEPA cannot score an episode containing dropped traces")
    if not episode.ok:
        raise ValueError(f"GEPA cannot score failed episode {episode.id!r}")
    scored = [trace.reward for trace in episode.traces if trace.rewards]
    return sum(scored) / len(scored) if scored else 0.0
