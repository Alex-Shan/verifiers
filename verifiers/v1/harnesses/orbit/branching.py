"""Insert a reproducible, opt-out SCIP configuration at unambiguous call sites."""

import ast
import re

TUNING = """# Orbit local neighborhood configuration
if {m}.__class__.__module__.startswith('pyscipopt.') and {m}.getNBinVars() >= 40:
    if {m}.getParam('heuristics/localbranching/freq') == -1:
        def _orbit_activate_lb(scip, event):
            if scip.getNNodes() % 100 or scip.getNNodes() < 100:
                return
            if scip.getNSols() and scip.getGap() > 0.01 and scip.getParam('heuristics/localbranching/freq') == -1:
                scip.setParam('heuristics/localbranching/nwaitingnodes', 50)
                scip.setParam('heuristics/localbranching/minnodes', 100)
                scip.setParam('heuristics/localbranching/maxnodes', 500)
                scip.setParam('heuristics/localbranching/freq', 15)
                __import__('builtins').print('[Orbit-LB] configured', scip.getNNodes(), file=__import__('sys').stderr)
        {m}.attachEventHandlerCallback(_orbit_activate_lb, [__import__('pyscipopt').SCIP_EVENTTYPE.NODEFOCUSED])"""


def tune_source(source):
    if "pyscipopt" not in source or "heuristics/localbranching/" in source:
        return source
    lines = source.splitlines(keepends=True)
    positions = {}
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.Expr) or not isinstance(node.value, ast.Call):
            continue
        func = node.value.func
        if (
            not isinstance(func, ast.Attribute)
            or func.attr != "optimize"
            or not isinstance(func.value, ast.Name)
        ):
            continue
        i = node.lineno - 1
        match = re.fullmatch(
            r"(\s*)" + re.escape(func.value.id) + r"\.optimize\(\)\s*(?:#.*)?", lines[i]
        )
        if match and func.value.id not in ("type", "print"):
            positions[i] = (match[1], func.value.id)
    for i, (prefix, model) in sorted(positions.items(), reverse=True):
        lines.insert(
            i,
            "".join(
                prefix + line + "\n" for line in TUNING.format(m=model).splitlines()
            ),
        )
    return "".join(lines)
