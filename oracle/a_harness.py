"""Run upstream notebooks and scripts outside Colab and record what their solvers return.

A notebook is executed cell by cell in one namespace. Shell lines are dropped, plots go to a non-interactive
backend, and the solvers are replaced as follows so that a run is reproducible and proves optimality:

  CP-SAT                  same solver, but 4 workers, default subsolvers, a longer time limit,
                          optionally linearization level 2
  cbc, glpk               HiGHS with a zero gap
  ipopt                   ipopt (path in the environment variable IPOPT, otherwise from PATH)
  NEOS / cplex            gurobipy for quadratic constraints, HiGHS otherwise

Everything else that is changed is passed as `patches` and is visible in the a_*.py scripts.
"""

import contextlib
import io
import json
import os
import re
import sys
import tempfile
import traceback
import types
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import pyomo.environ as pyo  # noqa: E402
from ortools.sat.python import cp_model  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
EXPECTED = ROOT / "oracle" / "expected_a.json"
UPSTREAM = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else None
REAL_FACTORY = pyo.SolverFactory
CASES = {}
SOLVES = []  # (status name, objective value, best bound) of every CP-SAT solve of the running notebook
TIME_LIMIT = 900
LINEARIZATION = 1  # 2 helps on instances with circuits


class CpSolver(cp_model.CpSolver):
    def solve(self, model, callback=None):
        self.parameters.subsolvers.clear()
        self.parameters.num_search_workers = 0
        self.parameters.num_workers = 4
        self.parameters.linearization_level = LINEARIZATION
        self.parameters.max_time_in_seconds = TIME_LIMIT
        status = super().solve(model, callback)
        found = status in (cp_model.OPTIMAL, cp_model.FEASIBLE)
        SOLVES.append((self.status_name(status), self.objective_value if found else None, self.best_objective_bound))
        return status

    def Solve(self, model, callback=None):  # noqa: N802
        return self.solve(model, callback)


class PyomoSolver:
    """Stands in for SolverFactory(...) and SolverManagerFactory('neos')."""

    def __init__(self, name):
        self.name = name
        self.options = {}

    def solve(self, model, **kwargs):
        if self.name == "ipopt":
            return REAL_FACTORY("ipopt", executable=os.environ.get("IPOPT", "ipopt")).solve(model)
        quadratic = any(
            c.body.polynomial_degree() == 2 for c in model.component_data_objects(pyo.Constraint, active=True)
        )
        if quadratic:
            opt = REAL_FACTORY("gurobi_direct")
            opt.options["MIPGap"] = 0
        else:
            opt = REAL_FACTORY("appsi_highs")
            opt.options["mip_rel_gap"] = 0
            opt.options["mip_abs_gap"] = 1e-6
        return opt.solve(model)


def _fake_modules():
    colab = types.ModuleType("google.colab")
    colab.drive = types.SimpleNamespace(mount=lambda *a, **k: None)
    colab.files = types.SimpleNamespace(download=lambda *a, **k: None)
    sys.modules["google.colab"] = colab


@contextlib.contextmanager
def _patched_solvers():
    originals = pyo.SolverFactory, pyo.SolverManagerFactory, cp_model.CpSolver
    pyo.SolverFactory = lambda name, **kwargs: PyomoSolver(name)
    pyo.SolverManagerFactory = lambda name: PyomoSolver(name)
    cp_model.CpSolver = CpSolver
    try:
        yield
    finally:
        pyo.SolverFactory, pyo.SolverManagerFactory, cp_model.CpSolver = originals


def code_cells(name):
    path = UPSTREAM / name
    if name.endswith(".py"):
        return {0: path.read_text()}
    cells = json.loads(path.read_text())["cells"]
    return {n: "".join(c["source"]) for n, c in enumerate(cells) if c["cell_type"] == "code"}


def run(name, cells=None, patches=(), namespace=None, inject=None):
    """Execute the given cells of an upstream file and return the namespace.

    patches  (old, new) replacements; each must occur in at least one executed cell
    inject   {cell number: dict} variables to set right before that cell is executed
    """
    SOLVES.clear()
    _fake_modules()
    source = code_cells(name)
    unused = {old for old, _ in patches}
    namespace = {"__name__": "__main__"} if namespace is None else namespace
    here = os.getcwd()
    sys.path.insert(0, str(UPSTREAM))
    os.chdir(tempfile.mkdtemp())
    try:
        with _patched_solvers():
            for n in source if cells is None else cells:
                text = re.sub(r"^(\s*)[!%].*$", r"\1pass", source[n], flags=re.M)
                text = re.sub(r"^\s*solver\.parameters\.subsolvers\[:\] = .*$", "", text, flags=re.M)  # old API
                for old, new in patches:
                    if old in text:
                        unused.discard(old)
                        text = text.replace(old, new)
                namespace.update((inject or {}).get(n, {}))
                with contextlib.redirect_stdout(io.StringIO()):
                    exec(compile(text, f"{name}[{n}]", "exec"), namespace)
                plt.close("all")
    finally:
        os.chdir(here)
        sys.path.pop(0)
    assert not unused, f"{name}: patches not applied: {unused}"
    return namespace


def optimal(index=-1):
    status, objective, bound = SOLVES[index]
    assert status == "OPTIMAL", f"solve {index} ended with {status} {objective} {bound}"
    return objective


def data(name):
    return json.loads((DATA / name).read_text())


def points(name):
    """Node dictionary {number: (x, y, demand)} as the routing notebooks use it."""
    return {int(k): tuple(v) for k, v in data(name)["nodes"].items()}


def case(model, source, note=None, kind="executed", **extra):
    def register(function):
        CASES[f"models/{model}.py"] = (function, source, note, kind, extra)
        return function

    return register


def main():
    """python oracle/a_<part>.py <upstream checkout> [model name ...]"""
    wanted = sys.argv[2:]
    for model, (function, source, note, kind, extra) in CASES.items():
        if wanted and Path(model).stem not in wanted:
            continue
        entry = {"source": source, "kind": kind}
        if note:
            entry["note"] = note
        entry.update(extra)
        try:
            entry["expected"] = function()
        except Exception:
            traceback.print_exc()
            print(model, "FAILED", SOLVES, flush=True)
            continue
        expected = json.loads(EXPECTED.read_text()) if EXPECTED.exists() else {}
        expected[model] = entry
        EXPECTED.write_text(json.dumps(dict(sorted(expected.items())), indent=2, ensure_ascii=False) + "\n")
        print(model, entry["expected"], flush=True)
