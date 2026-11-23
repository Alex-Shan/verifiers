"""Log GEPA scores, decisions, and lineage to W&B."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from html import escape
from itertools import zip_longest
from math import isfinite
from pathlib import Path
from typing import TYPE_CHECKING, Any

from gepa.core.callbacks import (
    BudgetUpdatedEvent,
    CandidateAcceptedEvent,
    CandidateRejectedEvent,
    CandidateSelectedEvent,
    ErrorEvent,
    EvaluationEndEvent,
    EvaluationSkippedEvent,
    IterationEndEvent,
    IterationStartEvent,
    OptimizationEndEvent,
    ParetoFrontUpdatedEvent,
    ValsetEvaluatedEvent,
)
from gepa.visualization import candidate_tree_html_from_data

from verifiers.v1.gepa.config import GEPAConfig

if TYPE_CHECKING:
    from gepa.core.state import GEPAState
    from wandb import Table
    from wandb.sdk.wandb_run import Run


def _candidate_ids(ids: Sequence[int | None]) -> str:
    return ", ".join(str(idx) for idx in ids if idx is not None)


def _candidate_tree_with_prompts(state: GEPAState) -> str:
    tree = candidate_tree_html_from_data(
        candidates=[{} for _ in state.program_candidates],
        parents=state.parent_program_for_candidate,
        val_scores=state.program_full_scores_val_set,
        pareto_front_programs=state.program_at_pareto_front_valset,
    )
    # Keep candidate content in escaped HTML text nodes, outside the graph script.
    details = [
        (
            '<details id="candidate-prompts" style="padding:12px 20px;max-height:40vh;'
            'overflow:auto;flex-shrink:0;background:#fff">'
        ),
        "<summary>Candidate prompts</summary>",
    ]
    for idx, components in enumerate(state.program_candidates):
        details.append(
            f'<details id="candidate-prompt-{idx}"><summary>Candidate {idx}</summary>'
        )
        for name, text in components.items():
            details.append(
                '<div class="candidate-prompt-component">'
                f'<div class="tt-comp-name">{escape(name)}</div>'
                '<pre class="tt-comp-text" style="white-space:pre-wrap;overflow-wrap:anywhere">'
                f"<code>{escape(text, quote=False)}</code></pre></div>"
            )
        details.append("</details>")
    details.append("</details>")

    marker = "  tt.innerHTML = renderTooltip(idx);"
    show_prompts = """
  if (pinnedIdx === idx) {
    const candidate = document.getElementById("candidate-prompt-" + idx);
    if (candidate) {
      for (const block of candidate.querySelectorAll(".candidate-prompt-component")) {
        tt.appendChild(block.cloneNode(true));
      }
    }
  }
"""
    tree = tree.replace(marker, marker + show_prompts, 1)
    return tree.replace("</body>", "\n".join(details) + "\n</body>", 1)


class _WandbMetrics:
    def __init__(self, run: Run) -> None:
        self.run = run
        self.best_val_score = float("-inf")
        self.best_candidate_idx = 0
        self._tables: dict[str, Table] = {}
        self._pending_tables: set[str] = set()
        self._tree_size = 0
        self._objective_candidates = 0
        self._selected_parent = False
        self._parent_scores: list[list[float]] = []
        self._decisions: Counter[str] = Counter()
        self.run.define_metric("iteration")
        self.run.define_metric("*", step_metric="iteration")

    def _log(self, iteration: int, **values: Any) -> None:
        self.run.log({"iteration": iteration, **values})

    def _record(self, name: str, columns: list[str], rows: list[list[Any]]) -> None:
        if not rows:
            return
        from wandb import Table

        if name not in self._tables:
            self._tables[name] = Table(columns=columns, log_mode="INCREMENTAL")
        for row in rows:
            self._tables[name].add_data(*row)
        self._pending_tables.add(name)

    def _flush_media(self, iteration: int, **media: Any) -> None:
        media.update(
            {name: self._tables[name] for name in sorted(self._pending_tables)}
        )
        if media:
            self._log(iteration, **media)
            self._pending_tables.clear()

    def on_iteration_start(self, event: IterationStartEvent) -> None:
        self._selected_parent = False
        self._parent_scores.clear()
        self._decisions.clear()

    def on_candidate_selected(self, event: CandidateSelectedEvent) -> None:
        # GEPA's scalar is the first parent selected in the iteration.
        if not self._selected_parent:
            self._selected_parent = True
            self._log(
                event["iteration"],
                selected_program_candidate=event["candidate_idx"],
                selected_program_val_score=event["score"],
            )

    def on_evaluation_end(self, event: EvaluationEndEvent) -> None:
        scores = event["scores"]
        is_proposal = event["candidate_idx"] is None
        if not is_proposal:
            self._parent_scores.append(list(scores))
        if scores:
            metric = "train_proposal_score" if is_proposal else "train_parent_score"
            self._log(event["iteration"], **{metric: sum(scores) / len(scores)})

    def _record_decision(
        self,
        iteration: int,
        outcome: str,
        reason: str | None,
        candidate_idx: int | None,
        parent_ids: str | None,
        before: float | None,
        after: float | None,
    ) -> None:
        self._decisions[outcome] += 1
        self._record(
            "proposal_decisions",
            [
                "iteration",
                "outcome",
                "reason",
                "candidate_idx",
                "parent_ids",
                "before",
                "after",
            ],
            [[iteration, outcome, reason, candidate_idx, parent_ids, before, after]],
        )

    def on_candidate_accepted(self, event: CandidateAcceptedEvent) -> None:
        self._record_decision(
            event["iteration"],
            "accepted",
            None,
            event["new_candidate_idx"],
            _candidate_ids(event["parent_ids"]),
            None,
            event["new_score"],
        )

    def on_candidate_rejected(self, event: CandidateRejectedEvent) -> None:
        reason = event["reason"]
        if reason.startswith("Duplicate"):
            category = "duplicate"
        elif reason.startswith("Passed acceptance"):
            category = "selection"
        else:
            category = "acceptance"
        self._record_decision(
            event["iteration"],
            "rejected",
            category,
            None,
            None,
            event["old_score"],
            event["new_score"],
        )

    def on_evaluation_skipped(self, event: EvaluationSkippedEvent) -> None:
        reason = event["reason"]
        category = (
            reason if reason in {"no_trajectories", "all_scores_perfect"} else "other"
        )
        scores = event["scores"]
        self._record_decision(
            event["iteration"],
            "skipped",
            category,
            None,
            str(event["candidate_idx"]),
            sum(scores) if scores else None,
            None,
        )

    def on_valset_evaluated(self, event: ValsetEvaluatedEvent) -> None:
        iteration = event["iteration"]
        candidate_idx = event["candidate_idx"]
        parent_ids = _candidate_ids(event["parent_ids"])
        score = event["average_score"]
        is_best = event["is_best_program"]
        self.best_val_score = max(self.best_val_score, score)
        if is_best:
            self.best_candidate_idx = candidate_idx

        evaluated = event["num_examples_evaluated"]
        total = event["total_valset_size"]
        self._log(
            iteration,
            val_program_average=score,
            best_score_on_valset=self.best_val_score,
            new_program_idx=candidate_idx,
            val_evaluated_count_new_program=evaluated,
            val_total_count=total,
            best_program_as_per_agg_score_valset=self.best_candidate_idx,
            linear_pareto_front_program_idx=self.best_candidate_idx,
        )
        self._record(
            "candidates",
            [
                "iteration",
                "candidate_idx",
                "parent_ids",
                "valset_score",
                "is_best",
                "evaluated",
                "total",
            ],
            [[iteration, candidate_idx, parent_ids, score, is_best, evaluated, total]],
        )
        self._record(
            "valset_scores",
            ["iteration", "candidate_idx", "val_id", "score"],
            [
                [iteration, candidate_idx, str(val_id), value]
                for val_id, value in event["scores_by_val_id"].items()
            ],
        )
        if iteration == 0:
            self._log(iteration, valset_pareto_front_agg=score, total_candidates=1)
            self._flush_media(iteration)

    def on_pareto_front_updated(self, event: ParetoFrontUpdatedEvent) -> None:
        self._record(
            "pareto_front_updates",
            ["iteration", "candidate_ids", "displaced_candidate_ids"],
            [
                [
                    event["iteration"],
                    _candidate_ids(event["new_front"]),
                    _candidate_ids(event["displaced_candidates"]),
                ]
            ],
        )

    def on_budget_updated(self, event: BudgetUpdatedEvent) -> None:
        metrics = {
            "total_metric_calls": event["metric_calls_used"],
            "metric_calls_delta": event["metric_calls_delta"],
        }
        remaining = event["metric_calls_remaining"]
        if remaining is not None:
            metrics["metric_calls_remaining"] = remaining
        self._log(event["iteration"], **metrics)

    def on_error(self, event: ErrorEvent) -> None:
        self._log(
            event["iteration"],
            optimization_error_type=type(event["exception"]).__name__,
            optimization_will_continue=int(event["will_continue"]),
        )

    def _record_minibatches(self, iteration: int, trace: dict[str, Any]) -> None:
        proposals = []
        examples = []
        for index, task in enumerate(trace.get("tasks", [])):
            ids = task["subsample_ids"]
            before = task.get("subsample_scores")
            if before is None:
                before = (
                    self._parent_scores[index]
                    if index < len(self._parent_scores)
                    else []
                )
            after = task.get("new_subsample_scores", [])
            proposals.append(
                [
                    iteration,
                    index,
                    task["parent_idx"],
                    len(ids),
                    sum(before) if before else None,
                    sum(after) if after else None,
                ]
            )
            examples.extend(
                [iteration, index, str(example_id), old, new]
                for example_id, old, new in zip_longest(ids, before, after)
            )
        self._record(
            "proposals",
            [
                "iteration",
                "proposal_idx",
                "parent_idx",
                "batch_size",
                "subsample_score_before",
                "subsample_score_after",
            ],
            proposals,
        )
        self._record(
            "minibatch_scores",
            ["iteration", "proposal_idx", "sample_id", "score_before", "score_after"],
            examples,
        )

    def _record_frontier(
        self, iteration: int, state: GEPAState
    ) -> dict[str, float | int]:
        scores = state.pareto_front_valset
        front = state.program_at_pareto_front_valset
        self._record(
            "valset_pareto_front",
            ["iteration", "val_id", "best_score", "program_ids"],
            [
                [iteration, str(val_id), score, _candidate_ids(sorted(front[val_id]))]
                for val_id, score in scores.items()
            ],
        )
        for candidate_idx in range(
            self._objective_candidates, len(state.prog_candidate_objective_scores)
        ):
            objectives = state.prog_candidate_objective_scores[candidate_idx]
            if objectives:
                self._log(
                    iteration,
                    new_program_idx=candidate_idx,
                    **{
                        f"objective/{name}": score for name, score in objectives.items()
                    },
                )
                self._record(
                    "objective_scores",
                    ["iteration", "candidate_idx", "objective", "score"],
                    [
                        [iteration, candidate_idx, name, score]
                        for name, score in objectives.items()
                    ],
                )
        self._objective_candidates = len(state.prog_candidate_objective_scores)
        self._record(
            "objective_pareto_front",
            ["iteration", "objective", "best_score", "program_ids"],
            [
                [
                    iteration,
                    name,
                    score,
                    _candidate_ids(
                        sorted(state.program_at_pareto_front_objectives[name])
                    ),
                ]
                for name, score in state.objective_pareto_front.items()
            ],
        )
        finite_scores = [score for score in scores.values() if isfinite(score)]
        metrics: dict[str, float | int] = {
            "pareto_front_size": len({idx for ids in front.values() for idx in ids}),
        }
        if finite_scores:
            metrics["valset_pareto_front_agg"] = sum(finite_scores) / len(finite_scores)
        return metrics

    def _flush_state(self, iteration: int, state: GEPAState) -> None:
        parents = state.parent_program_for_candidate
        if len(parents) == self._tree_size:
            self._flush_media(iteration)
            return

        from wandb import Html

        tree = _candidate_tree_with_prompts(state)
        self._flush_media(iteration, candidate_tree=Html(tree, inject=False))
        self._tree_size = len(parents)

    def on_iteration_end(self, event: IterationEndEvent) -> None:
        iteration = event["iteration"]
        state = event["state"]
        trace = state.full_program_trace[-1]
        self._record_minibatches(iteration, trace)

        metrics = self._record_frontier(iteration, state)
        metrics.update(
            total_candidates=len(state.program_candidates),
            proposal_accepted=int(event["proposal_accepted"]),
            proposals_sampled=trace.get("n_tasks", 0),
            proposals_evaluated=sum(
                "new_subsample_scores" in task for task in trace.get("tasks", [])
            ),
            proposals_accepted=self._decisions["accepted"],
            proposals_rejected=self._decisions["rejected"],
            evaluations_skipped=self._decisions["skipped"],
            total_metric_calls=state.total_num_evals,
        )
        if "new_subsample_scores" in trace:
            before = sum(trace["subsample_scores"])
            after = sum(trace["new_subsample_scores"])
            metrics.update(
                subsample_score=before,
                new_subsample_score=after,
                **{"subsample/before": before, "subsample/after": after},
            )
        self._log(iteration, **metrics)
        self._flush_state(iteration, state)

    def on_optimization_end(self, event: OptimizationEndEvent) -> None:
        state = event["final_state"]
        iterations = event["total_iterations"] + 1
        if iterations == 0:
            self._log(iterations, **self._record_frontier(iterations, state))
        self._flush_state(iterations, state)
        self.run.summary.update(
            {
                "best_candidate_idx": event["best_candidate_idx"],
                "best_valset_score": self.best_val_score,
                "total_iterations": iterations,
                "total_metric_calls": event["total_metric_calls"],
                "total_candidates": len(state.program_candidates),
                "num_full_val_evals": state.num_full_ds_evals,
            }
        )


@contextmanager
def track_wandb_metrics(
    config: GEPAConfig, run_dir: Path | None, num_train: int, num_val: int
) -> Iterator[_WandbMetrics]:
    import wandb

    wandb_dir = run_dir / "wandb" if run_dir is not None else None
    if wandb_dir is not None:
        wandb_dir.mkdir(parents=True, exist_ok=True)
    with wandb.init(
        project=config.wandb_project,
        name=config.run.name,
        dir=str(wandb_dir) if wandb_dir is not None else None,
        settings=wandb.Settings(console="off", disable_code=True, disable_git=True),
        config={
            "model": config.model,
            "reflection_model": config.reflection_model or config.model,
            "num_train": num_train,
            "num_val": num_val,
            "proposal_parents": config.proposal_parents,
            "mutations_per_parent": config.mutations_per_parent,
            "reflection_batch_sampler": config.reflection_batch_sampler,
            "reflection_minibatch_size": config.reflection_minibatch_size,
            "minibatch_min_improvement": config.minibatch_min_improvement,
            "max_total_rollouts": config.max_total_rollouts,
            "max_iterations": config.max_iterations,
            "max_iterations_without_improvement": config.max_iterations_without_improvement,
            "max_concurrent": config.max_concurrent,
            "dispatch_per_minute": config.orchestrator.dispatch_per_minute,
            "seed": config.seed,
        },
    ) as run:
        yield _WandbMetrics(run)
