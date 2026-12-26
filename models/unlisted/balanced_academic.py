"""Balanced academic curriculum with decreasing load per period (balanced_academic.py)."""

import json
from pathlib import Path

import gamspy as gp

DATA = Path(__file__).resolve().parents[2] / "data" / "balanced_academic.json"


def solve(periods=8, min_load=10, max_load=24, min_courses=2, max_courses=10):
    data = json.loads(DATA.read_text())
    m = gp.Container()
    p = gp.Set(m, "p", records=range(1, periods + 1), description="periods")
    c = gp.Set(m, "c", records=list(data["credit"]), description="courses")
    k = gp.Alias(m, "k", c)
    credit = gp.Parameter(m, "credit", domain=c, records=list(data["credit"].items()))
    before = gp.Set(m, "before", domain=[c, k], records=data["before"], description="c is taken before k")
    x = gp.Variable(m, "x", "binary", [c, p])
    peak = gp.Variable(m, "peak", "integer", description="largest load")
    peak.lo[...] = min_load
    peak.up[...] = max_load
    load = gp.Sum(c, credit[c] * x[c, p])

    once = gp.Equation(m, "once", domain=c)
    once[c] = gp.Sum(p, x[c, p]) == 1
    few = gp.Equation(m, "few", domain=p)
    few[p] = gp.Sum(c, x[c, p]) >= min_courses
    many = gp.Equation(m, "many", domain=p)
    many[p] = gp.Sum(c, x[c, p]) <= max_courses
    low = gp.Equation(m, "low", domain=p)
    low[p] = load >= min_load
    high = gp.Equation(m, "high", domain=p)
    high[p] = load <= peak
    order = gp.Equation(m, "order", domain=[c, k])
    order[before[c, k]] = gp.Sum(p, p.val * x[c, p]) + 1 <= gp.Sum(p, p.val * x[k, p])
    decreasing = gp.Equation(m, "decreasing", domain=p)
    decreasing[p].where[~p.last] = load >= gp.Sum(c, credit[c] * x[c, p.lead(1)]) + 1
    curriculum = gp.Model(
        m, "curriculum", equations=m.getEquations(), problem="MIP", sense=gp.Sense.MIN, objective=peak
    )
    curriculum.solve(options=gp.Options(relative_optimality_gap=0, threads=4))
    assert curriculum.status == gp.ModelStatus.OptimalGlobal
    return {"objective": curriculum.objective_value}


if __name__ == "__main__":
    print(solve())
