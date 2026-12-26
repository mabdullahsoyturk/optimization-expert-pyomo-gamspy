"""Cover a grid of numbers with the ten dominoes 0-0 to 3-3, each used once (Tiling.py).

Upstream stops at one tiling; here all tilings are enumerated.
"""

import gamspy as gp
from _pool import all_solutions

GRID = [
    [2, 0, 1, 2, 1],
    [1, 3, 3, 3, 0],
    [2, 1, 0, 0, 2],
    [0, 1, 3, 3, 2],
]


def solve():
    value = {f"r{a}c{b}": v for a, row in enumerate(GRID) for b, v in enumerate(row)}
    spots = [(f"r{a}c{b}", f"r{a + 1}c{b}") for a in range(3) for b in range(5)]
    spots += [(f"r{a}c{b}", f"r{a}c{b + 1}") for a in range(4) for b in range(4)]

    m = gp.Container()
    i = gp.Set(m, "i", records=list(value), description="cells")
    p = gp.Set(m, "p", records=[f"{a}-{b}" for a, b in spots], description="places for a domino")
    s = gp.Set(m, "s", records=[f"d{a}{b}" for a in range(4) for b in range(a, 4)], description="dominoes")
    covers = gp.Set(m, "covers", domain=[p, i], records=[(f"{a}-{b}", k) for a, b in spots for k in (a, b)])
    shows = gp.Set(
        m,
        "shows",
        domain=[p, s],
        records=[(f"{a}-{b}", "d{}{}".format(*sorted((value[a], value[b])))) for a, b in spots],
    )
    lay = gp.Variable(m, "lay", "binary", p, description="a domino lies on place p")
    each_once = gp.Equation(m, "each_once", domain=s)
    each_once[s] = gp.Sum(shows[p, s], lay[p]) == 1
    no_overlap = gp.Equation(m, "no_overlap", domain=i)
    no_overlap[i] = gp.Sum(covers[p, i], lay[p]) <= 1
    tiling = gp.Model(m, "tiling", equations=m.getEquations(), problem="MIP", sense=gp.Sense.FEASIBILITY)
    tilings = [sorted(k for (k,), v in found["lay"].items() if v > 0.5) for found in all_solutions(tiling, lay)]
    return {"solutions": len(tilings), "tilings": sorted(tilings)}


if __name__ == "__main__":
    print(solve())
