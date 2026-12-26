"""All magic squares of order 3 (MagicSquare.ipynb).

All-different is written with one binary per cell and number.
"""

import gamspy as gp
from _pool import all_solutions


def solve(n=3):
    magic = n * (n * n + 1) // 2
    m = gp.Container()
    v = gp.Set(m, "v", records=range(1, n * n + 1), description="numbers")
    r = gp.Set(m, "r", records=range(1, n + 1), description="rows")
    c = gp.Alias(m, "c", r)
    y = gp.Variable(m, "y", "binary", [r, c, v], description="cell (r, c) holds number v")

    one_number = gp.Equation(m, "one_number", domain=[r, c])
    one_number[r, c] = gp.Sum(v, y[r, c, v]) == 1
    all_different = gp.Equation(m, "all_different", domain=v)
    all_different[v] = gp.Sum((r, c), y[r, c, v]) == 1
    row = gp.Equation(m, "row", domain=r)
    row[r] = gp.Sum((c, v), v.val * y[r, c, v]) == magic
    column = gp.Equation(m, "column", domain=c)
    column[c] = gp.Sum((r, v), v.val * y[r, c, v]) == magic
    diagonal = gp.Equation(m, "diagonal")
    diagonal[...] = gp.Sum(gp.Domain(r, c, v).where[r.val == c.val], v.val * y[r, c, v]) == magic
    antidiagonal = gp.Equation(m, "antidiagonal")
    antidiagonal[...] = gp.Sum(gp.Domain(r, c, v).where[r.val + c.val == n + 1], v.val * y[r, c, v]) == magic

    square = gp.Model(m, "square", equations=m.getEquations(), problem="MIP", sense=gp.Sense.FEASIBILITY)
    squares = []
    for solution in all_solutions(square, y):
        number = {(a, b): int(k) for (a, b, k), level in solution["y"].items() if level > 0.5}
        size = range(1, n + 1)
        squares.append([[number[str(a), str(b)] for b in size] for a in size])
    return {"solutions": len(squares), "squares": sorted(squares)}


if __name__ == "__main__":
    print(solve())
