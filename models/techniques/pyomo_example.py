"""Solve a model again after its objective coefficients change (Pyomo_example_on_Google_Colab.ipynb)."""

import gamspy as gp


def solve():
    m = gp.Container()
    i = gp.Set(m, "i", records=range(1, 6))
    c = gp.Parameter(m, "c", domain=i, description="profit")
    x = gp.Variable(m, "x", "positive", i)
    x.up[i] = 1
    # The model has no constraints; GAMS needs an equation, so the profit is defined by one.
    total = gp.Variable(m, "total")
    profit = gp.Equation(m, "profit")
    profit[...] = total == gp.Sum(i, c[i] * x[i])
    example = gp.Model(m, "example", equations=[profit], problem="LP", sense=gp.Sense.MAX, objective=total)

    objectives = []
    c[i] = gp.math.power(i.val, 3) + gp.math.sqr(i.val)
    for new in (None, [1, 3, -1, -3, 8]):
        if new:
            c.setRecords(list(enumerate(new, 1)))
        example.solve()
        assert example.status == gp.ModelStatus.OptimalGlobal
        objectives.append(example.objective_value)
    return {"objectives": objectives, "x": x.toDict()}


if __name__ == "__main__":
    print(solve())
