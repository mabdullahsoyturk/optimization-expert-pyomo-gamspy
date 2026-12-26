"""Nurikabe, first part of a model (Nurikabe_CP.py).

The upstream file is unfinished: it assigns every cell to the sea (area 0) or to one of the islands and fixes the
clue cells, but has no constraints for the sizes and the connection of the areas. It is translated as it is.
"""

import gamspy as gp

GRID = [
    [1, 0, 0, 0, 0],
    [0, 0, 0, 3, 0],
    [0, 0, 0, 0, 0],
    [0, 1, 0, 1, 0],
    [0, 0, 0, 0, 0],
]


def solve():
    clues = [f"r{r}c{c}" for r, row in enumerate(GRID) for c, v in enumerate(row) if v > 0]
    m = gp.Container()
    n = gp.Set(m, "n", records=[f"r{r}c{c}" for r in range(5) for c in range(5)], description="cells")
    a = gp.Set(m, "a", records=["sea"] + [f"island{k}" for k in range(1, len(clues) + 1)], description="areas")
    clue = gp.Set(m, "clue", domain=[n, a], records=[(cell, f"island{k}") for k, cell in enumerate(clues, 1)])
    assign = gp.Variable(m, "assign", "binary", [n, a])
    assign.fx[clue] = 1
    one_area = gp.Equation(m, "one_area", domain=n)
    one_area[n] = gp.Sum(a, assign[n, a]) == 1
    nurikabe = gp.Model(m, "nurikabe", equations=[one_area], problem="MIP", sense=gp.Sense.FEASIBILITY)
    nurikabe.solve()
    assert nurikabe.status == gp.ModelStatus.OptimalGlobal
    return {"assigned_cells": round(sum(assign.toDict().values()))}


if __name__ == "__main__":
    print(solve())
