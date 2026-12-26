"""Shortest tour that passes every point within a given distance (CSP-git-V1.ipynb).

The upstream README lists the notebook as a cutting stock problem, but it is a covering salesman problem: a point may be
left out if another point within the radius is on the tour. The order constraints of the notebook, which contain the
number of points on the tour, are replaced by the equivalent and shorter Miller-Tucker-Zemlin constraints.
"""

import json
from math import dist
from pathlib import Path

import gamspy as gp

DATA = Path(__file__).resolve().parents[2] / "data" / "supply_chain" / "covering_tour.json"
RADIUS = 0.07


def solve():
    points = {str(k + 1): p for k, p in enumerate(json.loads(DATA.read_text())["points"])}
    m = gp.Container()
    i = gp.Set(m, "i", records=list(points), description="points")
    j = gp.Alias(m, "j", i)
    d = gp.Parameter(
        m, "d", domain=[i, i], records=[(a, b, dist(points[a], points[b])) for a in points for b in points]
    )
    use = gp.Variable(m, "use", type="binary", domain=[i, i], description="tour goes from i to j")
    on_tour = gp.Variable(m, "on_tour", type="binary", domain=i)
    order = gp.Variable(m, "order", type="positive", domain=i)
    order.up[i] = gp.Card(i)
    on_tour.fx["1"], order.fx["1"] = 1, 1

    enter = gp.Equation(m, "enter", domain=i)
    enter[i] = gp.Sum(j.where[~i.sameAs(j)], use[j, i]) == on_tour[i]
    leave = gp.Equation(m, "leave", domain=i)
    leave[i] = gp.Sum(j.where[~i.sameAs(j)], use[i, j]) == on_tour[i]
    both = gp.Equation(m, "both", domain=[i, i], description="an arc needs both ends on the tour")
    both[i, j].where[~i.sameAs(j)] = use[i, j] + use[j, i] <= on_tour[i]
    cover = gp.Equation(m, "cover", domain=i)
    cover[i] = on_tour[i] + gp.Sum(j.where[~i.sameAs(j) & (d[i, j] < RADIUS)], on_tour[j]) >= 1
    follow = gp.Equation(m, "follow", domain=[i, i])
    follow[i, j].where[~i.sameAs(j) & (gp.Ord(j) > 1)] = order[i] - order[j] + gp.Card(i) * use[i, j] <= gp.Card(i) - 1

    model = gp.Model(
        m,
        "covering",
        equations=m.getEquations(),
        problem="MIP",
        sense="min",
        objective=gp.Sum([i, j], d[i, j] * use[i, j].where[~i.sameAs(j)]),
    )
    model.solve(options=gp.Options(relative_optimality_gap=0, threads=4, time_limit=600))
    assert model.status == gp.ModelStatus.OptimalGlobal, model.status
    following = {a: b for (a, b), v in use.toDict().items() if v > 0.5}
    tour = ["1"]
    while following[tour[-1]] != "1":
        tour.append(following[tour[-1]])
    return {"objective": model.objective_value, "tour": tour}


if __name__ == "__main__":
    print(solve())
