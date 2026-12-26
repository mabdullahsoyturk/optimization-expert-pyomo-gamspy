"""LinkedIn Queens: one queen per row, column and region, none touching (Linkedin_CP_Puzzle.ipynb)."""

import gamspy as gp
from _pool import all_solutions

REGIONS = [
    "000000077",
    "000888777",
    "008828877",
    "088222887",
    "082224487",
    "188244887",
    "138848856",
    "131888556",
    "111111166",
]


def solve():
    size = len(REGIONS)
    m = gp.Container()
    r = gp.Set(m, "r", records=range(1, size + 1), description="rows and columns")
    c, r2, c2 = gp.Alias(m, "c", r), gp.Alias(m, "r2", r), gp.Alias(m, "c2", r)
    k = gp.Set(m, "k", records=[f"region{a}" for a in range(size)], description="regions")
    region = gp.Set(
        m,
        "region",
        domain=[k, r, c],
        records=[(f"region{s}", a, b) for a, row in enumerate(REGIONS, 1) for b, s in enumerate(row, 1)],
    )
    queen = gp.Variable(m, "queen", "binary", [r, c])
    rows = gp.Equation(m, "rows", domain=r)
    rows[r] = gp.Sum(c, queen[r, c]) <= 1
    columns = gp.Equation(m, "columns", domain=c)
    columns[c] = gp.Sum(r, queen[r, c]) <= 1
    regions = gp.Equation(m, "regions", domain=k)
    regions[k] = gp.Sum(region[k, r, c], queen[r, c]) == 1
    touching = gp.Equation(m, "touching", domain=[r, c, r2, c2])
    touching[r, c, r2, c2].where[(r2.val == r.val + 1) & (gp.math.abs(c2.val - c.val) == 1)] = (
        queen[r, c] + queen[r2, c2] <= 1
    )
    queens = gp.Model(m, "queens", equations=m.getEquations(), problem="MIP", sense=gp.Sense.FEASIBILITY)
    solutions = [
        [[int(a), int(b)] for (a, b), level in found["queen"].items() if level > 0.5]
        for found in all_solutions(queens, queen)
    ]
    return {"solutions": len(solutions), "queens": sorted(solutions[0])}


if __name__ == "__main__":
    print(solve())
