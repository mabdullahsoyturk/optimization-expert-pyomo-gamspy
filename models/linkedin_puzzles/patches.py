"""LinkedIn Patches: cut a board into rectangles of given size or shape (patches_puzzle_CP_final.py).

Also covers patches_puzzle_CP.py, an earlier version of the same model.

Upstream uses interval variables and a 2D no-overlap constraint. Here all rectangles that fit a clue and contain no
other clue are listed, and an exact cover of the board is chosen.
"""

import gamspy as gp
from _pool import all_solutions

N = 8
CLUES = {  # (row, column): (number of cells, shape)
    (1, 3): (4, None),
    (1, 6): (None, "square"),
    (2, 2): (3, None),
    (2, 7): (3, "tall"),
    (3, 1): (2, None),
    (3, 3): (6, None),
    (3, 6): (None, "wide"),
    (3, 8): (None, "tall"),
    (6, 1): (None, "tall"),
    (6, 3): (None, "wide"),
    (6, 6): (12, None),
    (6, 8): (2, None),
    (7, 2): (5, "wide"),
    (7, 7): (3, None),
    (8, 3): (None, "wide"),
    (8, 6): (4, None),
}
FITS = {
    None: lambda height, width: True,
    "square": lambda height, width: height == width,
    "tall": lambda height, width: height > width,
    "wide": lambda height, width: height < width,
}


def rectangles(clue):
    """Cell lists of all rectangles for the clue at `clue`."""
    size, shape = CLUES[clue]
    for top in range(1, clue[0] + 1):
        for bottom in range(clue[0], N + 1):
            for left in range(1, clue[1] + 1):
                for right in range(clue[1], N + 1):
                    height, width = bottom - top + 1, right - left + 1
                    cells = [(a, b) for a in range(top, bottom + 1) for b in range(left, right + 1)]
                    if (
                        size in (None, height * width)
                        and FITS[shape](height, width)
                        and [cell for cell in cells if cell in CLUES] == [clue]
                    ):
                        yield cells


def solve():
    options = {f"{a}_{b}_{k}": cells for a, b in CLUES for k, cells in enumerate(rectangles((a, b)))}
    m = gp.Container()
    c = gp.Set(m, "c", records=[f"{a}_{b}" for a in range(1, N + 1) for b in range(1, N + 1)], description="cells")
    o = gp.Set(m, "o", records=list(options), description="rectangles")
    clue = gp.Set(m, "clue", domain=[c, o], records=[(name.rsplit("_", 1)[0], name) for name in options])
    covers = gp.Set(
        m, "covers", domain=[o, c], records=[(name, f"{a}_{b}") for name, cells in options.items() for a, b in cells]
    )
    use = gp.Variable(m, "use", "binary", o)
    cover = gp.Equation(m, "cover", domain=c)
    cover[c] = gp.Sum(covers[o, c], use[o]) == 1
    one_each = gp.Equation(m, "one_each", domain=c)
    one_each[c].where[gp.Sum(clue[c, o], 1) > 0] = gp.Sum(clue[c, o], use[o]) == 1
    patches = gp.Model(m, "patches", equations=m.getEquations(), problem="MIP", sense=gp.Sense.FEASIBILITY)
    solutions = [[k for (k,), v in s["use"].items() if v > 0.5] for s in all_solutions(patches, use)]
    grid = [[0] * N for _ in range(N)]
    for number, clue_cell in enumerate(CLUES, 1):
        name = next(k for k in solutions[0] if k.rsplit("_", 1)[0] == f"{clue_cell[0]}_{clue_cell[1]}")
        for a, b in options[name]:
            grid[a - 1][b - 1] = number
    return {"solutions": len(solutions), "grid": grid}


if __name__ == "__main__":
    print(solve())
