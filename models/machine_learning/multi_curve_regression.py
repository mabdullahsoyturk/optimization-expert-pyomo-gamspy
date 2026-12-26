"""Fitting three parabolas to random points, each point to one of them (regression-multiline-V4.ipynb).

The sum of the absolute errors is minimized. The notebook uses 20 points and stops at a gap of 50 percent; here the
first 14 points are used, so that the optimum can be proven.
"""

import json
from pathlib import Path

import gamspy as gp

DATA = Path(__file__).resolve().parents[2] / "data" / "machine_learning" / "multi_curve_regression.json"
POINTS, CURVES, TERMS, BIG = 14, 3, 3, 4


def solve():
    data = json.loads(DATA.read_text())
    points = list(zip(data["x"], data["y"]))[:POINTS]
    m = gp.Container()
    i = gp.Set(m, "i", records=[f"p{k + 1}" for k in range(len(points))], description="points")
    k = gp.Set(m, "k", records=[f"curve{q + 1}" for q in range(CURVES)])
    t = gp.Set(m, "t", records=[f"power{q}" for q in range(TERMS)], description="terms of the polynomial")
    y = gp.Parameter(m, "y", domain=i, records=[(f"p{q + 1}", p[1]) for q, p in enumerate(points)])
    power = gp.Parameter(
        m,
        "power",
        domain=[i, t],
        records=[(f"p{q + 1}", f"power{e}", p[0] ** e) for q, p in enumerate(points) for e in range(TERMS)],
    )
    c = gp.Variable(m, "c", domain=[k, t], description="coefficients")
    c.lo[k, t], c.up[k, t] = -100, 100
    r = gp.Variable(m, "r", type="positive", domain=i, description="absolute error")
    u = gp.Variable(m, "u", type="binary", domain=[i, k], description="point belongs to the curve")

    above = gp.Equation(m, "above", domain=[i, k])
    above[i, k] = gp.Sum(t, c[k, t] * power[i, t]) - y[i] <= r[i] + BIG * (1 - u[i, k])
    below = gp.Equation(m, "below", domain=[i, k])
    below[i, k] = gp.Sum(t, c[k, t] * power[i, t]) - y[i] >= -r[i] - BIG * (1 - u[i, k])
    one = gp.Equation(m, "one", domain=i)
    one[i] = gp.Sum(k, u[i, k]) == 1
    order = gp.Equation(m, "order", domain=k, description="curves are sorted by their number of points")
    order[k].where[gp.Ord(k) > 1] = gp.Sum(i, u[i, k.lag(1)]) <= gp.Sum(i, u[i, k])
    used = gp.Equation(m, "used", domain=k)
    used[k] = gp.Sum(i, u[i, k]) >= 1
    model = gp.Model(m, "curves", equations=m.getEquations(), problem="MIP", sense="min", objective=gp.Sum(i, r[i]))
    model.solve(options=gp.Options(relative_optimality_gap=0, threads=4, time_limit=600))
    assert model.status == gp.ModelStatus.OptimalGlobal, model.status
    return {
        "objective": model.objective_value,
        "coefficients": c.toDict(),
        "curve": {a: b for (a, b), v in u.toDict().items() if v > 0.5},
    }


if __name__ == "__main__":
    print(solve())
