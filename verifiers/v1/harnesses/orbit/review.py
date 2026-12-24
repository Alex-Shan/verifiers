"""Per-stage public constraint review for Orbit."""

import json
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from verifiers.v1.harnesses.orbit.program import execute


REVIEW = {
    "type": "function",
    "function": {
        "name": "review",
        "description": (
            "Check the serialized submission independently. Supply rules (array of public constraint names) "
            "and code (Python reading public inputs and actual saved files, no solver import). "
            "Call check(name, condition, evidence) for EACH rule, exactly matching its name. "
            "Call objective(value) with the recomputed finite number. No arguments reruns the last check."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "rules": {"type": "array", "items": {"type": "string"}},
                "code": {"type": "string"},
            },
            "additionalProperties": False,
        },
    },
}

CHECK_SCRIPT = """
import json, math, sys
rules, code = json.load(sys.stdin)
seen, failures, scores = set(), [], []
def check(name, condition, evidence):
    if name not in rules:
        raise ValueError("Undeclared rule: " + str(name))
    if not str(evidence).strip():
        raise ValueError("Provide evidence")
    if name not in seen:
        print(name, str(evidence)[:240])
    seen.add(name)
    if not condition and len(failures)<8:
        failures.append((name, str(evidence)[:240]))
def objective(value):
    numeric = float(value)
    if not math.isfinite(numeric):
        raise ValueError("Invalid objective")
    scores.append(numeric)
exec(compile(code, "<review>", "exec"), {"check":check, "objective":objective, "__name__":"__main__"})
missing = sorted(set(rules)-seen)
print("uncovered",missing,"violations",failures,"objective",scores[:3])
print("review:issues" if missing or failures or len(scores)!=1 else "review:checked")
"""


class Review:
    def __init__(self):
        self.saved = None
        self.status = "pending"

    def run(self, params, seconds):
        self.status = "incomplete"
        if params:
            rules, code = params["rules"], params["code"]
            if (
                not isinstance(rules, list)
                or not rules
                or any(not isinstance(r, str) or not r.strip() for r in rules)
                or len(set(rules)) != len(rules)
                or not isinstance(code, str)
            ):
                raise ValueError("Provide distinct nonempty rule names and Python code")
            compile(code, "<review>", "exec")
            self.saved = json.dumps([rules, code]).encode()
        if self.saved is None:
            raise ValueError("Provide rules and code for the first review")
        result = execute(
            ["python", "-c", CHECK_SCRIPT], min(45, seconds), stdin_data=self.saved
        )
        if result.startswith("exit=0\n"):
            for label in ("checked", "issues"):
                if result.rstrip().endswith("review:" + label):
                    self.status = label
        return result

    def feedback(self, before, after):
        # An updated log alone doesn't invalidate the submission.
        touched = {
            p for p in before.keys() | after.keys() if before.get(p) != after.get(p)
        }
        if any(not (p.startswith("solve_log") and p.endswith(".md")) for p in touched):
            if self.status in ("checked", "issues"):
                self.status = "stale"
        hint = {
            "issues": "Repair the reported discrepancies and rerun review.",
            "stale": "Artifacts changed. Rerun review with {}.",
            "incomplete": "Fix the checker before relying on it.",
            "checked": "Self-check only. Reconcile rule coverage with the public specification.",
            "pending": "Review saved decisions against public rules before finishing.",
        }
        return " review=" + self.status + " " + hint[self.status]
