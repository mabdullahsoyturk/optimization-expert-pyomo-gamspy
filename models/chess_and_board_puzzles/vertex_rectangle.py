"""Colour a grid so that no rectangle has four corners of one colour (vertex_rectangle.ipynb)."""

import gamspy as gp


def solve(rows=10, columns=10, colours=4):
    m = gp.Container()
    i = gp.Set(m, "i", records=range(1, max(rows, columns) + 1), description="rows and columns")
    j, i2, j2 = gp.Alias(m, "j", i), gp.Alias(m, "i2", i), gp.Alias(m, "j2", i)
    c = gp.Set(m, "c", records=range(1, colours + 1), description="colours")
    x = gp.Variable(m, "x", "binary", [i, j, c])
    one_colour = gp.Equation(m, "one_colour", domain=[i, j])
    one_colour[i, j] = gp.Sum(c, x[i, j, c]) == 1
    rectangle = gp.Equation(m, "rectangle", domain=[i, j, i2, j2, c])
    rectangle[i, j, i2, j2, c].where[(i.val < i2.val) & (j.val < j2.val)] = (
        x[i, j, c] + x[i, j2, c] + x[i2, j, c] + x[i2, j2, c] <= 3
    )
    first_row = gp.Sum((j, c), c.val * x["1", j, c])
    last_row = gp.Sum((j, c), c.val * x[str(rows), j, c])
    last_column = gp.Sum((i, c), c.val * x[i, str(columns), c])
    first_column = gp.Sum((i, c), c.val * x[i, "1", c])
    order_rows = gp.Equation(m, "order_rows")
    order_rows[...] = first_row <= last_row
    order_columns = gp.Equation(m, "order_columns")
    order_columns[...] = last_column <= first_column
    order_both = gp.Equation(m, "order_both")
    order_both[...] = last_column + first_column <= first_row + last_row

    colouring = gp.Model(m, "colouring", equations=m.getEquations(), problem="MIP", sense=gp.Sense.FEASIBILITY)
    colouring.solve(options=gp.Options(threads=4))
    assert colouring.status == gp.ModelStatus.OptimalGlobal
    colour = {(int(a), int(b)): int(k) for (a, b, k), level in x.toDict().items() if level > 0.5}
    bad = sum(
        colour[a, b] == colour[a, d] == colour[e, b] == colour[e, d]
        for a in range(1, rows + 1)
        for e in range(a + 1, rows + 1)
        for b in range(1, columns + 1)
        for d in range(b + 1, columns + 1)
    )
    return {"feasible": True, "rectangles_of_one_colour": bad}


if __name__ == "__main__":
    print(solve())
