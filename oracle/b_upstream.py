"""Execute an upstream notebook or script and hand back its namespace.

The code runs unchanged apart from
  * shell lines (`!pip`, `%pip`), which are dropped,
  * plotting: matplotlib and google.colab are replaced by inert stand-ins,
  * Pyomo solvers: cbc, glpk, HiGHS and NEOS requests are answered by a local HiGHS with a zero gap
    (the notebooks stop CBC at gaps between 2 % and 40 %) or by a local ipopt for nonlinear models,
  * CP-SAT runs with four workers (one when it enumerates),
  * the textual edits a caller passes; every edit must match, so upstream changes are noticed.
"""

import contextlib
import io
import json
import os
import random
import sys
from pathlib import Path
from unittest.mock import MagicMock

import networkx as nx
import numpy as np
import pyomo.environ as pyo
from ortools.sat.python import cp_model

UPSTREAM = Path(os.environ["UPSTREAM"]).resolve()
IPOPT = os.environ.get("IPOPT", "ipopt")

plt = MagicMock(name="pyplot")
plt.subplots.side_effect = lambda nrows=1, ncols=1, **k: (
    MagicMock(),
    [MagicMock() for _ in range(nrows * ncols)] if nrows * ncols > 1 else MagicMock(),
)
matplotlib = MagicMock(name="matplotlib", pyplot=plt)
for module in (
    "matplotlib",
    "matplotlib.patches",
    "matplotlib.colors",
    "matplotlib.font_manager",
    "google.colab",
    "skimage",
    "skimage.transform",
):
    sys.modules[module] = MagicMock(name=module)
sys.modules["matplotlib"] = matplotlib
sys.modules["matplotlib.pyplot"] = plt
nx.draw = MagicMock()


class LocalSolver:
    def __init__(self, name=None, **kwargs):
        self.options = {}

    def solve(self, model, **kwargs):
        nonlinear = any(
            c.body.polynomial_degree() not in (0, 1) for c in model.component_data_objects(pyo.Constraint, active=True)
        )
        if nonlinear:
            return ORIGINAL_FACTORY("ipopt", executable=IPOPT).solve(model)
        solver = ORIGINAL_FACTORY("appsi_highs")
        solver.config.mip_gap = 0
        solver.highs_options = {"threads": 2}
        return solver.solve(model)


ORIGINAL_FACTORY = pyo.SolverFactory
pyo.SolverFactory = LocalSolver
pyo.SolverManagerFactory = LocalSolver

WORKERS = 4
SOLVES = []  # (model, solver, status) of every CP-SAT solve since the last run()
original_solve = cp_model.CpSolver.solve


def recording_solve(self, model, solution_callback=None):
    self.parameters.num_search_workers = 0
    self.parameters.num_workers = 1 if self.parameters.enumerate_all_solutions else WORKERS
    status = original_solve(self, model, solution_callback)
    SOLVES.append((model, self, status))
    return status


cp_model.CpSolver.solve = recording_solve


def source(name):
    text = (UPSTREAM / name).read_text()
    if name.endswith(".ipynb"):
        cells = [c for c in json.loads(text)["cells"] if c["cell_type"] == "code"]
        text = "\n\n".join("".join(c["source"]) for c in cells)
        text = "\n".join(line for line in text.split("\n") if not line.startswith(("!", "%")))
    return text


def run(name, *edits, seed=0, upto=None, **variables):
    """Run upstream file `name` after replacing `old` by `new` for every (old, new) in `edits`.

    `upto` cuts the source before that text; `variables` are put in the namespace first.
    """
    text = source(name)
    for old, new in edits:
        assert old in text, f"{name}: {old!r} not found"
        text = text.replace(old, new)
    if upto:
        assert upto in text, f"{name}: {upto!r} not found"
        text = text[: text.index(upto)]
    random.seed(seed)
    np.random.seed(seed)  # noqa: NPY002
    SOLVES.clear()
    os.chdir(UPSTREAM)
    sys.path[:] = [str(UPSTREAM)] + [p for p in sys.path if p != str(UPSTREAM)]
    sys.dont_write_bytecode = True
    namespace = {"__name__": "__main__", **variables}
    printed = io.StringIO()
    with contextlib.redirect_stdout(printed):
        exec(compile(text, name, "exec"), namespace)
    namespace["printed"] = printed.getvalue()
    return namespace


def exclude(model, solver, variables):
    """Forbid the solution of `solver`, judged by `variables`."""
    differs = []
    for v in variables:
        b = model.new_bool_var("")
        model.add(v != solver.value(v)).only_enforce_if(b)
        differs.append(b)
    model.add_bool_or(differs)


def count(model, variables):
    """Number of distinct value tuples of `variables` over the solutions of `model`, by one exhaustive search."""

    class Collector(cp_model.CpSolverSolutionCallback):
        def on_solution_callback(self):
            found.add(tuple(self.value(v) for v in variables))

    variables, found = list(variables), set()
    solver = cp_model.CpSolver()
    solver.parameters.enumerate_all_solutions = True
    solver.parameters.num_workers = 1
    assert original_solve(solver, model, Collector()) == cp_model.OPTIMAL
    return len(found)


def enumerate_values(model, variables, limit=1000):
    """All distinct value tuples of `variables` over the solutions of `model`."""
    variables, found = list(variables), []
    while len(found) < limit:
        solver = cp_model.CpSolver()
        solver.parameters.num_workers = WORKERS
        status = original_solve(solver, model)
        if status == cp_model.INFEASIBLE:
            return found
        assert status == cp_model.OPTIMAL
        found.append(tuple(solver.value(v) for v in variables))
        exclude(model, solver, variables)
    raise RuntimeError("too many solutions")


def is_unique(model, variables):
    """True if the last recorded solution is the only one, judged by `variables`."""
    exclude(model, SOLVES[-1][1], list(variables))
    status = original_solve(cp_model.CpSolver(), model)
    assert status in (cp_model.INFEASIBLE, cp_model.OPTIMAL)
    return status == cp_model.INFEASIBLE


def is_unique_pyomo(instance, binaries):
    """True if no other assignment of `binaries` is feasible."""
    binaries = [v for v in binaries if not v.fixed and v.value is not None]
    instance.exclude = pyo.Constraint(expr=sum(1 - v if v.value > 0.5 else v for v in binaries) >= 1)
    try:
        LocalSolver().solve(instance)
    except (RuntimeError, ValueError) as error:  # raised by the HiGHS interface when there is no solution to load
        assert "infeasible" in str(error).lower() or "feasible solution was not found" in str(error)
        return True
    return False
