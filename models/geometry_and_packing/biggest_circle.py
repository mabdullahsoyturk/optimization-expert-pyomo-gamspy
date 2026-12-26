"""Largest circle around the centre with equally many blue and green points (blue-green-points-biggest_circle.ipynb).

The 25 random points are stored in data/biggest_circle.json.
"""

import json
from pathlib import Path

import gamspy as gp

DATA = Path(__file__).resolve().parents[2] / "data" / "biggest_circle.json"


def solve():
    points = json.loads(DATA.read_text())
    m = gp.Container()
    i = gp.Set(m, "i", records=range(1, len(points) + 1), description="points")
    green = gp.Set(m, "green", domain=i, records=[k for k, (*_, c) in enumerate(points, 1) if c])
    distance = gp.Parameter(
        m,
        "distance",
        domain=i,
        records=[(k, ((x - 0.5) ** 2 + (y - 0.5) ** 2) ** 0.5) for k, (x, y, _) in enumerate(points, 1)],
    )
    x = gp.Variable(m, "x", "binary", i, description="point is inside")
    radius = gp.Variable(m, "radius", "positive")
    count = gp.Variable(m, "count", "positive", description="points of each colour inside")
    radius.up[...] = 0.5
    count.lo[...] = 1
    count.up[...] = len(points)
    inside = gp.Equation(m, "inside", domain=i)
    inside[i] = distance[i] <= radius + 2 * (1 - x[i]) - 0.01
    outside = gp.Equation(m, "outside", domain=i)
    outside[i] = distance[i] >= 0.01 + radius - 2 * x[i]
    blue_points = gp.Equation(m, "blue_points")
    blue_points[...] = gp.Sum(i.where[~green[i]], x[i]) == count
    green_points = gp.Equation(m, "green_points")
    green_points[...] = gp.Sum(green[i], x[i]) == count
    circle = gp.Model(m, "circle", equations=m.getEquations(), problem="MIP", sense=gp.Sense.MAX, objective=radius)
    circle.solve(options=gp.Options(relative_optimality_gap=0))
    assert circle.status == gp.ModelStatus.OptimalGlobal
    return {"objective": circle.objective_value, "count": count.toValue()}


if __name__ == "__main__":
    print(solve())
