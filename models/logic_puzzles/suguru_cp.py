"""Suguru (tectonic): fill each block with 1..size, no equal numbers touch (Suguru_CP.ipynb)."""

import gamspy as gp

BLOCKS = [
    [(1, 1), (1, 2), (2, 1), (2, 2), (3, 1)],
    [(1, 3), (1, 4), (1, 5), (2, 3), (2, 4)],
    [(1, 6), (1, 7), (2, 5), (2, 6), (3, 5)],
    [(1, 8), (2, 7), (2, 8), (3, 6), (3, 7)],
    [(1, 9), (2, 9), (3, 9), (4, 8), (4, 9)],
    [(3, 8)],
    [(5, 8)],
    [(5, 9), (6, 8), (6, 9), (7, 8), (7, 9)],
    [(4, 6), (4, 7), (5, 6), (5, 7), (6, 7)],
    [(5, 5), (6, 5), (6, 6), (7, 4), (7, 5)],
    [(5, 2), (5, 3), (6, 3), (6, 4), (7, 3)],
    [(3, 3), (3, 4), (4, 4), (4, 5), (5, 4)],
    [(3, 2), (4, 1), (4, 2), (4, 3), (5, 1)],
    [(6, 1), (6, 2), (7, 1), (7, 2)],
    [(7, 6), (7, 7)],
]
GIVEN = {
    (1, 1): 1,
    (2, 2): 2,
    (3, 1): 4,
    (1, 4): 1,
    (2, 8): 3,
    (3, 3): 4,
    (3, 9): 4,
    (4, 4): 1,
    (5, 1): 4,
    (5, 3): 5,
    (5, 5): 4,
    (5, 7): 5,
    (6, 8): 3,
    (7, 5): 2,
    (7, 9): 5,
}


def solve():
    m = gp.Container()
    c = gp.Set(m, "c", records=range(1, 10), description="columns")
    r = gp.Set(m, "r", records=range(1, 8), description="rows")
    v = gp.Set(m, "v", records=range(1, 6), description="numbers")
    b = gp.Set(m, "b", records=[f"b{k}" for k in range(len(BLOCKS))], description="blocks")
    r2, c2 = gp.Alias(m, "r2", r), gp.Alias(m, "c2", c)
    block = gp.Set(
        m, "block", domain=[b, r, c], records=[(f"b{k}", *cell) for k, cells in enumerate(BLOCKS) for cell in cells]
    )
    size = gp.Parameter(m, "size", domain=b)
    size[b] = gp.Sum(block[b, r, c], 1)

    x = gp.Variable(m, "x", "binary", [r, c, v], description="cell (r, c) holds number v")
    one_number = gp.Equation(m, "one_number", domain=[r, c])
    one_number[r, c] = gp.Sum(v, x[r, c, v]) == 1
    all_different = gp.Equation(m, "all_different", domain=[b, v])
    all_different[b, v] = gp.Sum(block[b, r, c], x[r, c, v]) == gp.Number(1).where[v.val <= size[b]]
    touching = gp.Equation(m, "touching", domain=[r, c, r2, c2, v])
    touching[r, c, r2, c2, v].where[
        (gp.math.sqr(r.val - r2.val) + gp.math.sqr(c.val - c2.val) <= 2) & (10 * r.val + c.val < 10 * r2.val + c2.val)
    ] = x[r, c, v] + x[r2, c2, v] <= 1
    x.fx[gp.Set(m, "given", domain=[r, c, v], records=[(*cell, n) for cell, n in GIVEN.items()])] = 1

    suguru = gp.Model(m, "suguru", equations=m.getEquations(), problem="MIP", sense=gp.Sense.FEASIBILITY)
    suguru.solve()
    assert suguru.status == gp.ModelStatus.OptimalGlobal
    number = {(int(i), int(j)): int(k) for (i, j, k), level in x.toDict().items() if level > 0.5}
    return {"grid": [[number[i, j] for j in range(1, 10)] for i in range(1, 8)]}


if __name__ == "__main__":
    print(solve())
