"""Shikaku: split a grid into areas of given size, one clue per area (Shikaku-puzzle-github.ipynb).

The upstream model asks for connected areas, supported by a flow from each clue, but never states that they must be
rectangles as the rules of Shikaku demand; its saved solution contains other shapes. The model is kept as it is.
The objective counts the assigned cells and is the same for every solution. Upstream reads the grid from a file
that is not in the repository; the grid here is the one printed in the notebook.
"""

import gamspy as gp

GRID = [
    [0, 0, 6, 0, 0, 0, 0, 3, 0, 0],
    [0, 4, 0, 0, 0, 0, 0, 0, 4, 0],
    [4, 0, 3, 0, 0, 0, 0, 3, 0, 4],
    [0, 0, 0, 2, 0, 0, 9, 0, 0, 0],
    [0, 0, 0, 0, 2, 3, 0, 0, 0, 0],
    [0, 0, 0, 0, 3, 4, 0, 0, 0, 0],
    [0, 0, 0, 2, 0, 0, 6, 0, 0, 0],
    [6, 0, 3, 0, 0, 0, 0, 4, 0, 6],
    [0, 6, 0, 0, 0, 0, 0, 0, 6, 0],
    [0, 0, 4, 0, 0, 0, 0, 3, 0, 0],
]


def solve():
    n = len(GRID)
    value = {f"r{a}c{b}": v for a, row in enumerate(GRID) for b, v in enumerate(row)}
    place = {f"r{a}c{b}": (a, b) for a in range(n) for b in range(n)}
    m = gp.Container()
    i = gp.Set(m, "i", records=list(value), description="cells")
    j = gp.Alias(m, "j", i)
    k = gp.Set(m, "k", domain=i, records=[key for key, v in value.items() if v > 0], description="cells with a clue")
    size = gp.Parameter(m, "size", domain=i, records=[(key, v) for key, v in value.items() if v > 0])
    row = gp.Parameter(m, "row", domain=i, records=[(key, a) for key, (a, _) in place.items()])
    col = gp.Parameter(m, "col", domain=i, records=[(key, b) for key, (_, b) in place.items()])
    distance = gp.Parameter(m, "distance", domain=[i, j])
    distance[i, j] = gp.math.sqrt(gp.math.sqr(row[i] - row[j]) + gp.math.sqr(col[i] - col[j]))
    empty = gp.Set(m, "empty", domain=i)
    empty[i] = ~k[i]
    near = gp.Set(m, "near", domain=[k, i, j], description="arcs that carry flow of area k")
    near[k, i, j] = (distance[i, j] == 1) & (empty[i] | (distance[i, k] == 0)) & (empty[j] | (distance[j, k] == 0))

    x = gp.Variable(m, "x", "binary", [i, k], description="cell i belongs to the area of clue k")
    flow = gp.Variable(m, "flow", "positive", [k, i, j])
    source = gp.Variable(m, "source", "positive", k)
    flow.up[k, i, j] = 1
    source.up[k] = 1
    x.fx[i, k].where[empty[i] & (distance[i, k] > size[k])] = 0
    x.fx[k, k] = 1

    one_area = gp.Equation(m, "one_area", domain=i)
    one_area[i] = gp.Sum(k, x[i, k]) == 1
    area = gp.Equation(m, "area", domain=k)
    area[k] = gp.Sum(empty[i], x[i, k]) == size[k] - 1
    balance = gp.Equation(m, "balance", domain=[k, i])
    balance[k, i].where[empty[i] | (distance[i, k] == 0)] = source[k].where[distance[i, k] == 0] - x[
        i, k
    ] / n**2 == gp.Sum(near[k, i, j], flow[k, i, j]) - gp.Sum(near[k, j, i], flow[k, j, i])
    leave = gp.Equation(m, "leave", domain=[k, i, j])
    leave[near[k, i, j]].where[empty[i] & empty[j]] = flow[k, i, j] <= x[i, k]
    enter = gp.Equation(m, "enter", domain=[k, i, j])
    enter[near[k, i, j]].where[empty[i] & empty[j]] = flow[k, i, j] <= x[j, k]

    shikaku = gp.Model(
        m,
        "shikaku",
        equations=m.getEquations(),
        problem="MIP",
        sense=gp.Sense.MIN,
        objective=gp.Sum((empty[i], k), x[i, k]),
    )
    shikaku.solve(options=gp.Options(relative_optimality_gap=0))
    assert shikaku.status == gp.ModelStatus.OptimalGlobal
    areas = {}
    for (cell, clue), level in x.toDict().items():
        if level > 0.5:
            areas.setdefault(clue, []).append(cell)
    return {"objective": shikaku.objective_value, "areas": areas}


if __name__ == "__main__":
    print(solve())
