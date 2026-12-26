"""Box of at most 150 x 150 with the largest sum of point values (Largest_box_CP.ipynb).

Upstream compares every point with the four sides of the box through conditional constraints. Here every side is a
choice among all integer coordinates, which gives a much stronger model. The 500 random points are stored in
data/largest_box.json.
"""

import json
from pathlib import Path

import gamspy as gp

DATA = Path(__file__).resolve().parents[2] / "data" / "largest_box.json"


def solve(coordinates=1000, side=150):
    points = json.loads(DATA.read_text())
    m = gp.Container()
    v = gp.Set(m, "v", records=range(coordinates + 1), description="coordinates")
    d = gp.Set(m, "d", records=["x", "y"], description="directions")
    i = gp.Set(m, "i", records=[f"p{k}" for k in range(len(points))], description="points")
    at = gp.Set(
        m,
        "at",
        domain=[i, d, v],
        records=[(f"p{k}", axis, pt[n]) for k, pt in enumerate(points) for n, axis in enumerate("xy")],
    )
    value = gp.Parameter(m, "value", domain=i, records=[(f"p{k}", pt[2]) for k, pt in enumerate(points)])

    low = gp.Variable(m, "low", "binary", [d, v], description="the box starts at v")
    high = gp.Variable(m, "high", "binary", [d, v], description="the box ends at v")
    started = gp.Variable(m, "started", "positive", [d, v], description="the box starts at v or before")
    ended = gp.Variable(m, "ended", "positive", [d, v], description="the box ends before v")
    inside = gp.Variable(m, "inside", "binary", i)
    one_low = gp.Equation(m, "one_low", domain=d)
    one_low[d] = gp.Sum(v, low[d, v]) == 1
    one_high = gp.Equation(m, "one_high", domain=d)
    one_high[d] = gp.Sum(v, high[d, v]) == 1
    count_low = gp.Equation(m, "count_low", domain=[d, v])
    count_low[d, v] = started[d, v] == started[d, v.lag(1)] + low[d, v]
    count_high = gp.Equation(m, "count_high", domain=[d, v])
    count_high[d, v] = ended[d, v] == ended[d, v.lag(1)] + high[d, v.lag(1)]
    not_empty = gp.Equation(m, "not_empty", domain=[d, v])
    not_empty[d, v] = high[d, v] <= started[d, v.lag(1)]
    not_long = gp.Equation(m, "not_long", domain=[d, v], description="ends at most `side` after the start")
    not_long[d, v] = low[d, v] <= ended[d, v.lead(side + 1)] + gp.Number(1).where[v.val + side >= coordinates]
    after_low = gp.Equation(m, "after_low", domain=[i, d])
    after_low[i, d] = inside[i] <= gp.Sum(at[i, d, v], started[d, v])
    before_high = gp.Equation(m, "before_high", domain=[i, d])
    before_high[i, d] = inside[i] <= 1 - gp.Sum(at[i, d, v], ended[d, v])
    is_inside = gp.Equation(m, "is_inside", domain=i)
    is_inside[i] = inside[i] >= 1 + gp.Sum(at[i, d, v], started[d, v] - ended[d, v] - 1)

    box = gp.Model(
        m,
        "box",
        equations=m.getEquations(),
        problem="MIP",
        sense=gp.Sense.MAX,
        objective=gp.Sum(i, value[i] * inside[i]),
    )
    box.solve(options=gp.Options(relative_optimality_gap=0, threads=4))
    assert box.status == gp.ModelStatus.OptimalGlobal

    def side_of(variable, axis):
        return next(int(a) for (e, a), level in variable.toDict().items() if e == axis and level > 0.5)

    return {"objective": box.objective_value, "box": {e: [side_of(low, e), side_of(high, e)] for e in ("x", "y")}}


if __name__ == "__main__":
    print(solve())
