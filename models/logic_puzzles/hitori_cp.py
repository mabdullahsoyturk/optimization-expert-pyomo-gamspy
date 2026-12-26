"""Hitori: shade cells so that no number repeats among the unshaded cells of a line (Hitori_CP.ipynb).

Upstream allows at most one unshaded copy of a repeated number per row but demands exactly one per column;
this is kept. Connectivity of the unshaded cells is enforced with a single-commodity flow, as upstream.
"""

import gamspy as gp

GRID = [
    [9, 4, 7, 7, 4, 1, 11, 11, 10, 2, 6, 12],
    [6, 4, 1, 8, 9, 5, 12, 3, 5, 11, 7, 10],
    [10, 11, 10, 2, 7, 9, 7, 6, 8, 3, 12, 2],
    [7, 9, 8, 6, 9, 12, 3, 10, 5, 8, 1, 6],
    [4, 1, 6, 11, 8, 5, 4, 10, 6, 12, 5, 9],
    [2, 11, 4, 12, 10, 11, 1, 1, 7, 5, 9, 10],
    [8, 12, 5, 3, 4, 10, 1, 10, 9, 5, 5, 6],
    [5, 8, 11, 12, 12, 8, 5, 7, 4, 10, 3, 1],
    [1, 5, 12, 7, 3, 7, 9, 7, 11, 5, 4, 5],
    [3, 7, 6, 10, 1, 4, 6, 5, 2, 1, 2, 8],
    [10, 5, 2, 11, 1, 3, 7, 3, 6, 9, 3, 4],
    [1, 8, 3, 4, 3, 6, 2, 9, 1, 2, 7, 7],
]


def solve():
    size = len(GRID)
    cells = size * size
    m = gp.Container()
    r = gp.Set(m, "r", records=range(1, size + 1), description="rows and columns")
    c, r2, c2 = (gp.Alias(m, name, r) for name in ("c", "r2", "c2"))
    v = gp.Set(m, "v", records=range(1, size + 1), description="numbers")
    holds = gp.Set(
        m,
        "holds",
        domain=[r, c, v],
        records=[(a + 1, b + 1, value) for a, row in enumerate(GRID) for b, value in enumerate(row)],
    )
    near = gp.Set(m, "near", domain=[r, c, r2, c2], description="orthogonal neighbours")
    near[r, c, r2, c2] = gp.math.abs(r.ord - r2.ord) + gp.math.abs(c.ord - c2.ord) == 1

    shaded = gp.Variable(m, "shaded", "binary", [r, c])
    root = gp.Variable(m, "root", "binary", [r, c], description="cell that feeds the connectivity flow")
    source = gp.Variable(m, "source", "positive", [r, c])
    flow = gp.Variable(m, "flow", "positive", [r, c, r2, c2])

    balance = gp.Equation(m, "balance", domain=[r, c])
    balance[r, c] = source[r, c] - (1 - shaded[r, c]) == gp.Sum(
        near[r, c, r2, c2], flow[r, c, r2, c2] - flow[r2, c2, r, c]
    )
    source_at_root = gp.Equation(m, "source_at_root", domain=[r, c])
    source_at_root[r, c] = source[r, c] <= cells * root[r, c]
    source_unshaded = gp.Equation(m, "source_unshaded", domain=[r, c])
    source_unshaded[r, c] = source[r, c] <= cells * (1 - shaded[r, c])
    one_root = gp.Equation(m, "one_root")
    one_root[...] = gp.Sum((r, c), root[r, c]) == 1
    not_adjacent = gp.Equation(m, "not_adjacent", domain=[r, c, r2, c2])
    not_adjacent[near[r, c, r2, c2]] = shaded[r, c] + shaded[r2, c2] <= 1
    out_of_shaded = gp.Equation(m, "out_of_shaded", domain=[r, c, r2, c2])
    out_of_shaded[near[r, c, r2, c2]] = flow[r, c, r2, c2] <= cells * (1 - shaded[r, c])
    into_shaded = gp.Equation(m, "into_shaded", domain=[r, c, r2, c2])
    into_shaded[near[r, c, r2, c2]] = flow[r, c, r2, c2] <= cells * (1 - shaded[r2, c2])
    row_unique = gp.Equation(m, "row_unique", domain=[r, v])
    row_unique[r, v].where[gp.Sum(holds[r, c, v], 1) > 1] = gp.Sum(holds[r, c, v], 1 - shaded[r, c]) <= 1
    column_unique = gp.Equation(m, "column_unique", domain=[c, v])
    column_unique[c, v].where[gp.Sum(holds[r, c, v], 1) > 1] = gp.Sum(holds[r, c, v], 1 - shaded[r, c]) == 1

    hitori = gp.Model(m, "hitori", equations=m.getEquations(), problem="MIP", sense=gp.Sense.FEASIBILITY)
    hitori.solve()
    assert hitori.status == gp.ModelStatus.OptimalGlobal
    level = shaded.toDict()
    rows = range(1, size + 1)
    return {"grid": ["".join("#" if level[str(a), str(b)] > 0.5 else "." for b in rows) for a in rows]}


if __name__ == "__main__":
    print(solve())
