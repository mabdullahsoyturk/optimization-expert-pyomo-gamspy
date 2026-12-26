"""Binairo: fill a grid with 0 and 1, balanced, no three alike in a row, all lines distinct (Bonairo puzzle .ipynb).

Lines are compared through the number their binary digits encode, as upstream.
"""

import gamspy as gp

PUZZLE = [
    "    0 1 0   ",
    "  1   00  10",
    "  1         ",
    "     1 00 0 ",
    "           1",
    "      1 0 11",
    "011         ",
    "       0 00 ",
    "   11  0    ",
    "          00",
    "1  0 1  0   ",
    "    11 1   0",
]


def solve():
    n = len(PUZZLE)
    big_m = 2 ** (n + 1)
    m = gp.Container()
    r = gp.Set(m, "r", records=range(1, n + 1), description="rows")
    c = gp.Set(m, "c", records=range(1, n + 1), description="columns")
    r2, c2 = gp.Alias(m, "r2", r), gp.Alias(m, "c2", c)

    x = gp.Variable(m, "x", "binary", [r, c])
    row_code = gp.Variable(m, "row_code", "free", r)
    column_code = gp.Variable(m, "column_code", "free", c)
    row_larger = gp.Variable(m, "row_larger", "binary", [r, r2])
    column_larger = gp.Variable(m, "column_larger", "binary", [c, c2])
    row_code.lo[r] = 1
    row_code.up[r] = 2**n
    column_code.lo[c] = 1
    column_code.up[c] = 2**n

    column_balance = gp.Equation(m, "column_balance", domain=c)
    column_balance[c] = gp.Sum(r, x[r, c]) == n / 2
    row_balance = gp.Equation(m, "row_balance", domain=r)
    row_balance[r] = gp.Sum(c, x[r, c]) == n / 2
    down = x[r, c] + x[r.lead(1), c] + x[r.lead(2), c]
    across = x[r, c] + x[r, c.lead(1)] + x[r, c.lead(2)]
    column_ones = gp.Equation(m, "column_ones", domain=[r, c])
    column_ones[r, c].where[r.ord <= n - 2] = down <= 2
    column_zeros = gp.Equation(m, "column_zeros", domain=[r, c])
    column_zeros[r, c].where[r.ord <= n - 2] = down >= 1
    row_ones = gp.Equation(m, "row_ones", domain=[r, c])
    row_ones[r, c].where[c.ord <= n - 2] = across <= 2
    row_zeros = gp.Equation(m, "row_zeros", domain=[r, c])
    row_zeros[r, c].where[c.ord <= n - 2] = across >= 1

    encode_row = gp.Equation(m, "encode_row", domain=r)
    encode_row[r] = gp.Sum(c, 2 ** (c.val - 1) * x[r, c]) == row_code[r]
    encode_column = gp.Equation(m, "encode_column", domain=c)
    encode_column[c] = gp.Sum(r, 2 ** (r.val - 1) * x[r, c]) == column_code[c]
    rows_above = gp.Equation(m, "rows_above", domain=[r, r2])
    rows_above[r, r2].where[r.ord > r2.ord] = row_code[r] - row_code[r2] >= 1 - big_m * (1 - row_larger[r, r2])
    rows_below = gp.Equation(m, "rows_below", domain=[r, r2])
    rows_below[r, r2].where[r.ord > r2.ord] = row_code[r] - row_code[r2] <= -1 + big_m * row_larger[r, r2]
    columns_above = gp.Equation(m, "columns_above", domain=[c, c2])
    columns_above[c, c2].where[c.ord > c2.ord] = column_code[c] - column_code[c2] >= 1 - big_m * (
        1 - column_larger[c, c2]
    )
    columns_below = gp.Equation(m, "columns_below", domain=[c, c2])
    columns_below[c, c2].where[c.ord > c2.ord] = column_code[c] - column_code[c2] <= -1 + big_m * column_larger[c, c2]

    for a, line in enumerate(PUZZLE, start=1):
        for b, digit in enumerate(line, start=1):
            if digit != " ":
                x.fx[str(a), str(b)] = int(digit)

    binairo = gp.Model(
        m, "binairo", equations=m.getEquations(), problem="MIP", sense=gp.Sense.MIN, objective=gp.Sum((r, c), x[r, c])
    )
    binairo.solve(options=gp.Options(relative_optimality_gap=0))
    assert binairo.status == gp.ModelStatus.OptimalGlobal
    level = x.toDict()
    grid = ["".join(str(round(level[str(a), str(b)])) for b in range(1, n + 1)) for a in range(1, n + 1)]
    return {"objective": binairo.objective_value, "grid": grid}


if __name__ == "__main__":
    print(solve())
