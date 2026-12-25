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


def test_standalone_search_settings(tmp_path):
    code = "from pyscipopt import Model\nif __name__=='__main__':\n    m=Model()\n    m.optimize()\n"
    result = P["publish"]("solve.py", code, seconds=1, root=tmp_path)
    assert "inserted" in result
    tuned = (tmp_path / "solve.py").read_text()
    assert P["tune_source"](tuned) == tuned
    assert "heuristics/localbranching/freq" in tuned
    assert "limits/time" not in tuned and "limits/gap" not in tuned
    for raw in (
        code.replace("m.optimize()", "if ok: m.optimize()"),
        code + "# heuristics/localbranching/freq",
        code.replace("m.optimize()", "text = 'm.optimize()'"),
    ):
        assert P["tune_source"](raw) == raw


def test_branch_trigger():
    from types import SimpleNamespace

    params = {"heuristics/localbranching/freq": -1}
    model = SimpleNamespace(getParam=params.get, setParam=params.__setitem__)
    code = P["tune_source"]("import pyscipopt\nm.optimize()\n")
    start = code.index("        def _orbit_activate_lb")
    stop = code.index("        m.attachEventHandlerCallback")
    import textwrap

    ns = {}
    exec(textwrap.dedent(code[start:stop]), ns)
    for n, count, gap in [(10, 1, 0.5), (100, 0, 1), (200, 1, 0.01), (300, 1, 0.02)]:
        model.getNNodes = lambda n=n: n
        model.getNSols = lambda count=count: count
        model.getGap = lambda gap=gap: gap
        ns["_orbit_activate_lb"](model, None)
        assert params["heuristics/localbranching/freq"] == (15 if n == 300 else -1)
