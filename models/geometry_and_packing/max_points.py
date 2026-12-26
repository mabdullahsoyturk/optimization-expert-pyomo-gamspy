"""Most points of a random cloud that keep a minimum distance (maxpoints-V2.ipynb).

The 500 random points are stored in data/max_points.json. The conflicts of points within a square of diagonal 0.2,
the minimum distance, are also stated for the whole square, which gives a better bound.
"""

import json
from pathlib import Path

import gamspy as gp

DATA = Path(__file__).resolve().parents[2] / "data" / "max_points.json"


def solve(minimum=0.2):
    points = dict(enumerate(json.loads(DATA.read_text()), 1))
    side = minimum / 2**0.5 * (1 - 1e-9)
    squares = set()
    for a, _ in points.values():
        strip = [k for k, (x, _) in points.items() if a <= x <= a + side]
        for k in strip:
            b = points[k][1]
            squares.add(frozenset(n for n in strip if b <= points[n][1] <= b + side))
    squares = [s for s in squares if len(s) > 2 and not any(s < t for t in squares)]

    m = gp.Container()
    i = gp.Set(m, "i", records=list(points), description="points")
    j = gp.Alias(m, "j", i)
    s = gp.Set(m, "s", records=[f"s{k}" for k in range(len(squares))], description="squares")
    within = gp.Set(m, "within", domain=[s, i], records=[(f"s{k}", n) for k, part in enumerate(squares) for n in part])
    x = gp.Parameter(m, "x", domain=i, records=[(k, p[0]) for k, p in points.items()])
    y = gp.Parameter(m, "y", domain=i, records=[(k, p[1]) for k, p in points.items()])
    pick = gp.Variable(m, "pick", "binary", i)
    apart = gp.Equation(m, "apart", domain=[i, j])
    apart[i, j].where[
        (i.val > j.val) & (gp.math.sqrt(gp.math.sqr(x[i] - x[j]) + gp.math.sqr(y[i] - y[j])) <= minimum)
    ] = pick[i] + pick[j] <= 1
    one_per_square = gp.Equation(m, "one_per_square", domain=s)
    one_per_square[s] = gp.Sum(within[s, i], pick[i]) <= 1
    cloud = gp.Model(
        m, "cloud", equations=m.getEquations(), problem="MIP", sense=gp.Sense.MAX, objective=gp.Sum(i, pick[i])
    )
    cloud.solve(options=gp.Options(relative_optimality_gap=0, threads=4))
    assert cloud.status == gp.ModelStatus.OptimalGlobal
    return {"objective": cloud.objective_value}


if __name__ == "__main__":
    print(solve())
