"""Tiny integer program: best solution and list of all solutions (simple_CP.py)."""

import gamspy as gp
from _pool import all_solutions


def solve():
    m = gp.Container()
    x = gp.Variable(m, "x", "integer")
    y = gp.Variable(m, "y", "integer")
    x.up[...] = 2
    y.up[...] = 2
    limit = gp.Equation(m, "limit")
    limit[...] = x + 5 * y <= 2
    best = gp.Model(m, "best", equations=[limit], problem="MIP", sense=gp.Sense.MAX, objective=x + y)
    best.solve(options=gp.Options(relative_optimality_gap=0))
    assert best.status == gp.ModelStatus.OptimalGlobal
    every = gp.Model(m, "every", equations=[limit], problem="MIP", sense=gp.Sense.FEASIBILITY)
    pairs = sorted([round(s["x"].get((), 0)), round(s["y"].get((), 0))] for s in all_solutions(every, x, y))
    return {"objective": best.objective_value, "solutions": len(pairs), "pairs": pairs}


if __name__ == "__main__":
    print(solve())
