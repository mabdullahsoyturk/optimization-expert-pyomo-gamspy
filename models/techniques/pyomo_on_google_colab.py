"""Small production LP used to test solver installations (Pyomo_on_Google_Colab.ipynb)."""

import gamspy as gp


def solve():
    m = gp.Container()
    x = gp.Variable(m, "x", "positive")
    y = gp.Variable(m, "y", "positive")
    demand = gp.Equation(m, "demand")
    demand[...] = x <= 40
    labor_a = gp.Equation(m, "labor_a")
    labor_a[...] = x + y <= 80
    labor_b = gp.Equation(m, "labor_b")
    labor_b[...] = 2 * x + y <= 100
    production = gp.Model(
        m,
        "production",
        equations=[demand, labor_a, labor_b],
        problem="LP",
        sense=gp.Sense.MAX,
        objective=40 * x + 30 * y,
    )
    production.solve()
    assert production.status == gp.ModelStatus.OptimalGlobal
    return {"objective": production.objective_value, "x": x.toValue(), "y": y.toValue()}


if __name__ == "__main__":
    print(solve())
