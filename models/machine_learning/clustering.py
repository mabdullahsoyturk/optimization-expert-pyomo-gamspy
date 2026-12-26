"""K-means and K-medoids clustering as optimization models (Clustering_Kmean_class.ipynb).

K-means has free centres and gives an MIQCP, K-medoids takes data points as centres and gives a MIP. The 30 points are
the ones printed in the notebook. The notebook stops the second model at a gap of 10 percent; here an implied equation
is added that makes its relaxation strong.
"""

import json
from pathlib import Path

import gamspy as gp

DATA = Path(__file__).resolve().parents[2] / "data" / "machine_learning" / "clustering.json"
CLUSTERS = 3


def solve():
    points = {f"p{k + 1}": p for k, p in enumerate(json.loads(DATA.read_text())["points"])}
    m = gp.Container()
    i = gp.Set(m, "i", records=list(points), description="points")
    i2 = gp.Alias(m, "i2", i)
    j = gp.Set(m, "j", records=["x", "y"], description="coordinates")
    k = gp.Set(m, "k", records=[f"k{q + 1}" for q in range(CLUSTERS)], description="clusters")
    k2 = gp.Alias(m, "k2", k)
    x = gp.Parameter(m, "x", domain=[i, j], records=[(p, c, v) for p, row in points.items() for c, v in zip("xy", row)])
    d2 = gp.Parameter(m, "d2", domain=[i, i], description="squared distance")
    d2[i, i2] = gp.Sum(j, gp.math.sqr(x[i, j] - x[i2, j]))
    big = max(sum((a - b) ** 2 for a, b in zip(p, q)) for p in points.values() for q in points.values())

    u = gp.Variable(m, "u", type="binary", domain=[i, k], description="point is in the cluster")
    mu = gp.Variable(m, "mu", domain=[k, j], description="centre")
    mu.lo[k, j], mu.up[k, j] = gp.Smin(i, x[i, j]), gp.Smax(i, x[i, j])
    d = gp.Variable(m, "d", type="positive", domain=[i, k], description="squared distance to the centre")
    d.up[i, k] = big
    one = gp.Equation(m, "one", domain=i)
    one[i] = gp.Sum(k, u[i, k]) == 1
    distance = gp.Equation(m, "distance", domain=[i, k])
    distance[i, k] = d[i, k] >= gp.Sum(j, gp.math.sqr(x[i, j] - mu[k, j])) - big * (1 - u[i, k])
    order = gp.Equation(m, "order", domain=[k, k])
    order[k, k2].where[gp.Ord(k) < gp.Ord(k2)] = mu[k, "x"] <= 0.01 + mu[k2, "x"]
    far = gp.Equation(m, "far", domain=[i, i, k], description="points far apart are not in one cluster")
    far[i, i2, k].where[(gp.Ord(i) < gp.Ord(i2)) & (d2[i, i2] > big / 2)] = u[i, k] + u[i2, k] <= 1
    means = gp.Model(
        m,
        "means",
        equations=[one, distance, order, far],
        problem="MIQCP",
        sense="min",
        objective=gp.Sum([i, k], d[i, k]),
    )
    options = gp.Options(relative_optimality_gap=0, absolute_optimality_gap=1e-6, threads=4, time_limit=600)
    means.solve(solver="CPLEX", options=options)
    assert means.status == gp.ModelStatus.OptimalGlobal, means.status
    centres = mu.toDict()

    medoid = gp.Variable(m, "medoid", type="binary", domain=[i, k], description="point is the centre")
    y = gp.Variable(m, "y", type="positive", domain=[i, i, k], description="i is the centre of the cluster of i2")
    y.up[i, i2, k] = 1
    one_centre = gp.Equation(m, "one_centre", domain=k)
    one_centre[k] = gp.Sum(i, medoid[i, k]) == 1
    inside = gp.Equation(m, "inside", domain=[i, k])
    inside[i, k] = medoid[i, k] <= u[i, k]
    y_centre = gp.Equation(m, "y_centre", domain=[i, i, k])
    y_centre[i, i2, k].where[~i.sameAs(i2)] = y[i, i2, k] <= medoid[i, k]
    y_member = gp.Equation(m, "y_member", domain=[i, i, k])
    y_member[i, i2, k].where[~i.sameAs(i2)] = y[i, i2, k] <= u[i2, k]
    y_product = gp.Equation(m, "y_product", domain=[i, i, k])
    y_product[i, i2, k].where[~i.sameAs(i2)] = y[i, i2, k] >= medoid[i, k] + u[i2, k] - 1
    y_inside = gp.Equation(m, "y_inside", domain=[i, i, k])
    y_inside[i, i2, k].where[~i.sameAs(i2)] = y[i, i2, k] <= u[i, k]
    member = gp.Equation(m, "member", domain=[i, k], description="implied: a member is the centre or has one")
    member[i2, k] = gp.Sum(i.where[~i.sameAs(i2)], y[i, i2, k]) + medoid[i2, k] == u[i2, k]
    medoid_order = gp.Equation(m, "medoid_order", domain=[k, k])
    medoid_order[k, k2].where[gp.Ord(k) < gp.Ord(k2)] = gp.Sum(i, x[i, "x"] * medoid[i, k]) <= 0.1 + gp.Sum(
        i, x[i, "x"] * medoid[i, k2]
    )
    medoids = gp.Model(
        m,
        "medoids",
        equations=[one, one_centre, inside, y_centre, y_member, y_product, y_inside, member, medoid_order],
        problem="MIP",
        sense="min",
        objective=gp.Sum([i, i2, k], d2[i, i2] * y[i, i2, k]),
    )
    medoids.solve(options=options)
    assert medoids.status == gp.ModelStatus.OptimalGlobal, medoids.status
    return {
        "objective_means": means.objective_value,
        "centres": centres,
        "objective_medoids": medoids.objective_value,
        "medoids": sorted(int(a[1:]) for (a, _), v in medoid.toDict().items() if v > 0.5),
    }


if __name__ == "__main__":
    print(solve())
