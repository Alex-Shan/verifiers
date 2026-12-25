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


def test_public_headers(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    (data / "cost.csv").write_text("id,rate,capacity\n1,0.5,9\n")
    (data / "config.json").write_text('{"service_min":0.95}')
    (data / "broken.json").write_text("{")
    (data / "link.csv").symlink_to(data / "cost.csv")
    f = tmp_path / "solve.py"
    f.write_text("print(id,rate)")
    audit = P["FieldAudit"](data)
    report = audit.report(tmp_path, [f.name])
    assert "absent=2 total=4" in report and "service_min" in report
    assert audit.report(tmp_path, [f.name]) == ""
    f.write_text("print(id,rate,capacity)")
    assert "absent=1" in audit.report(tmp_path, [f.name])
