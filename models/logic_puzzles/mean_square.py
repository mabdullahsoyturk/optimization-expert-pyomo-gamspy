"""Minimize a sum of squares of integers (MeanSquare.ipynb).

y[i] = x[i]^2 is linearized with one binary per value of x. The upstream loop adds y of the last index five times
instead of all y; this is kept and does not change the optimum of zero.
"""

import gamspy as gp


def solve():
    m = gp.Container()
    v = gp.Set(m, "v", records=range(11), description="values of x")
    i = gp.Set(m, "i", records=range(5))
    x = gp.Variable(m, "x", "integer", i)
    y = gp.Variable(m, "y", "integer", i)
    pick = gp.Variable(m, "pick", "binary", [i, v])
    x.up[i] = 10
    y.up[i] = 100

    one_value = gp.Equation(m, "one_value", domain=i)
    one_value[i] = gp.Sum(v, pick[i, v]) == 1
    value = gp.Equation(m, "value", domain=i)
    value[i] = x[i] == gp.Sum(v, v.val * pick[i, v])
    square = gp.Equation(m, "square", domain=i)
    square[i] = y[i] == gp.Sum(v, gp.math.sqr(v.val) * pick[i, v])

    squares = gp.Model(
        m, "squares", equations=m.getEquations(), problem="MIP", sense=gp.Sense.MIN, objective=5 * y["4"]
    )
    squares.solve(options=gp.Options(relative_optimality_gap=0))
    assert squares.status == gp.ModelStatus.OptimalGlobal
    return {"objective": squares.objective_value, "x_last": x.toDict()["4"], "y_last": y.toDict()["4"]}


if __name__ == "__main__":
    print(solve())
