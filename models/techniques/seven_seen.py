"""Haft-sin table: place seven of nine items and some extras far apart (7seenPyomo.ipynb).

The sum of the distances between all used positions of a 5 x 5 table is maximized.
"""

import gamspy as gp


def solve():
    place = {5 * a + b + 1: (a, b) for a in range(5) for b in range(5)}
    m = gp.Container()
    n = gp.Set(m, "n", records=list(place), description="positions, and numbers of the items")
    k = gp.Alias(m, "k", n)
    i = gp.Set(m, "i", domain=n, records=range(1, 13), description="items; the first nine start with S")
    distance = gp.Parameter(
        m,
        "distance",
        domain=[n, k],
        records=[
            (p, q, ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5)
            for p, a in place.items()
            for q, b in place.items()
            if p > q
        ],
    )
    item = gp.Variable(m, "item", "binary", n, description="item is on the table")
    used = gp.Variable(m, "used", "binary", n, description="position is used")
    link = gp.Variable(m, "link", "binary", [n, k], description="item stands on position")
    both = gp.Variable(m, "both", "positive", [n, k], description="both positions are used")
    both.up[n, k] = 1
    seven = gp.Equation(m, "seven")
    seven[...] = gp.Sum(i.where[i.val <= 9], item[i]) == 7
    extras = gp.Equation(m, "extras")
    extras[...] = gp.Sum(i.where[i.val > 9], item[i]) >= 1
    pair = n.val > k.val
    both_low = gp.Equation(m, "both_low", domain=[n, k])
    both_low[n, k].where[pair] = both[n, k] >= used[n] + used[k] - 1
    both_first = gp.Equation(m, "both_first", domain=[n, k])
    both_first[n, k].where[pair] = both[n, k] <= used[n]
    both_second = gp.Equation(m, "both_second", domain=[n, k])
    both_second[n, k].where[pair] = both[n, k] <= used[k]
    item_place = gp.Equation(m, "item_place", domain=n)
    item_place[i] = item[i] == gp.Sum(k, link[i, k])
    one_item = gp.Equation(m, "one_item", domain=n)
    one_item[k] = used[k] == gp.Sum(i, link[i, k])
    haft_sin = gp.Model(
        m,
        "haft_sin",
        equations=m.getEquations(),
        problem="MIP",
        sense=gp.Sense.MAX,
        objective=gp.Sum(gp.Domain(n, k).where[pair], distance[n, k] * both[n, k]),
    )
    haft_sin.solve(options=gp.Options(relative_optimality_gap=0, threads=4))
    assert haft_sin.status == gp.ModelStatus.OptimalGlobal
    return {"objective": haft_sin.objective_value}


if __name__ == "__main__":
    print(solve())
