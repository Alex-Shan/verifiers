"""Per-stage public constraint review for Orbit."""

import json
import time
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
            "Call objective(value) with the recomputed finite number. No arguments reruns the last check. "
            "Choose one binding semantic rule as target. Code runs normally with probe=False. "
            "Under if probe: change only an in-memory copy of a decision to violate target before "
            "the same checks run. Never modify files or change the checks for the probe."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "rules": {"type": "array", "items": {"type": "string"}},
                "target": {"type": "string"},
                "code": {"type": "string"},
            },
            "additionalProperties": False,
        },
    },
}

CHECK_SCRIPT = """
import json, math, sys
rules, code, target, probe = json.load(sys.stdin)
seen, failures, scores = set(), [], []
rejected=set()
def check(name, condition, evidence):
    if name not in rules:
        raise ValueError("Undeclared rule: " + str(name))
    if not str(evidence).strip():
        raise ValueError("Provide evidence")
    if name not in seen:
        print(name, str(evidence)[:240])
    seen.add(name)
    if not condition:
        rejected.add(name)
    if not condition and len(failures)<8:
        failures.append((name, str(evidence)[:240]))
def objective(value):
    numeric = float(value)
    if not math.isfinite(numeric):
        raise ValueError("Invalid objective")
    scores.append(numeric)
exec(compile(code, "<review>", "exec"), {"probe":probe, "check":check, "objective":objective, "__name__":"__main__"})
missing = sorted(set(rules)-seen)
print("uncovered",missing,"violations",failures,"objective",scores[:3])
if probe:
    print("probe:caught" if target in rejected else "probe:missed")
else:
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
            target = params.get("target")
            if target is not None and target not in rules:
                raise ValueError("Use an existing rule as target")
            self.saved = (rules, code, target)
        if self.saved is None:
            raise ValueError("Provide rules and code for the first review")
        start = time.monotonic()
        result = execute(
            ["python", "-c", CHECK_SCRIPT],
            min(45, seconds),
            stdin_data=json.dumps([*self.saved, False]).encode(),
        )
        if result.startswith("exit=0\n"):
            for label in ("checked", "issues"):
                if result.rstrip().endswith("review:" + label):
                    self.status = label
        if self.status != "checked":
            return result
        left = min(45, seconds) - (time.monotonic() - start)
        if not self.saved[2] or left < 2:
            return result + "\n[Probe] skipped"
        report = execute(
            ["python", "-c", CHECK_SCRIPT],
            min(left, 10),
            stdin_data=json.dumps([*self.saved, True]).encode(),
        )
        outcome = "error"
        if report.startswith("exit=0\n"):
            if report.rstrip().endswith("probe:caught"):
                outcome = "caught"
            elif report.rstrip().endswith("probe:missed"):
                outcome = "missed"
        note = "Synthetic negative control only. Do not repair the real submission based on this alone."
        if outcome != "caught":
            note += " Check the in-memory example and checker for blind spots."
        return result + f"\n[Probe] {outcome} {note}\n" + report[-750:]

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
