"""Two clusters with free centres and with data points as centres (Kmeans_Class.ipynb).

The points are the ones printed in the notebook (random seed 100). The big-M value 10000 of the notebook is replaced by
the largest squared distance that can occur in the first model and by the distance itself in the second one. The
notebook also runs the iterative K-means heuristic, which contains no optimization model and is not translated.
"""

import json
from pathlib import Path

import gamspy as gp

DATA = Path(__file__).resolve().parents[2] / "data" / "machine_learning" / "kmeans.json"


def solve():
    points = json.loads(DATA.read_text())["points"]
    m = gp.Container()
    i = gp.Set(m, "i", records=range(1, len(points) + 1), description="points")
    j = gp.Alias(m, "j", i)
    c = gp.Set(m, "c", records=["c1", "c2"], description="clusters")
    f = gp.Set(m, "f", records=["x1", "x2"], description="coordinates")
    value = gp.Parameter(
        m,
        "value",
        domain=[i, f],
        records=[(k + 1, a, v) for k, p in enumerate(points) for a, v in zip(("x1", "x2"), p)],
    )
    d2 = gp.Parameter(m, "d2", domain=[i, i], description="squared distance")
    d2[i, j] = gp.Sum(f, gp.math.sqr(value[i, f] - value[j, f]))
    big = sum((max(p[k] for p in points) - min(p[k] for p in points)) ** 2 for k in (0, 1))
    options = gp.Options(relative_optimality_gap=0, absolute_optimality_gap=1e-4, threads=4, time_limit=600)

    x = gp.Variable(m, "x", type="binary", domain=[i, c], description="point is in the cluster")
    mu = gp.Variable(m, "mu", domain=[c, f], description="centre")
    mu.lo[c, f], mu.up[c, f] = gp.Smin(i, value[i, f]), gp.Smax(i, value[i, f])
    d = gp.Variable(m, "d", type="positive", domain=[i, c], description="squared distance to the centre")
    d.up[i, c] = 5000
    one = gp.Equation(m, "one", domain=i)
    one[i] = gp.Sum(c, x[i, c]) == 1
    distance = gp.Equation(m, "distance", domain=[i, c])
    distance[i, c] = d[i, c] >= gp.Sum(f, gp.math.sqr(mu[c, f] - value[i, f])) - big * (1 - x[i, c])
    means = gp.Model(
        m, "means", equations=[one, distance], problem="MIQCP", sense="min", objective=gp.Sum([i, c], d[i, c])
    )
    means.solve(solver="CPLEX", options=options)
    assert means.status == gp.ModelStatus.OptimalGlobal, means.status

    assign = gp.Variable(m, "assign", type="binary", domain=[i, i], description="j is the centre of i")
    centre = gp.Variable(m, "centre", type="binary", domain=i)
    cost = gp.Variable(m, "cost", type="positive", domain=[i, i])
    cost.up[i, j] = 5000
    one_centre = gp.Equation(m, "one_centre", domain=i)
    one_centre[i] = gp.Sum(j, assign[i, j]) == 1
    is_centre = gp.Equation(m, "is_centre", domain=[i, i])
    is_centre[i, j] = assign[i, j] <= centre[j]
    two = gp.Equation(m, "two")
    two[...] = gp.Sum(j, centre[j]) == 2
    define_cost = gp.Equation(m, "define_cost", domain=[i, i])
    define_cost[i, j] = cost[i, j] >= d2[i, j] * assign[i, j]
    exemplars = gp.Model(
        m,
        "exemplars",
        equations=[one_centre, is_centre, two, define_cost],
        problem="MIP",
        sense="min",
        objective=gp.Sum([i, j], cost[i, j]),
    )
    exemplars.solve(options=options)
    assert exemplars.status == gp.ModelStatus.OptimalGlobal, exemplars.status
    return {
        "objective_means": means.objective_value,
        "centres": mu.toDict(),
        "objective_exemplars": exemplars.objective_value,
        "exemplars": [int(k) for k, v in centre.toDict().items() if v > 0.5],
    }


if __name__ == "__main__":
    print(solve())
