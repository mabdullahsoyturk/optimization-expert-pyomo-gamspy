"""Change a parameter and solve again (mutable prarameter.ipynb)."""

import gamspy as gp


def solve():
    m = gp.Container()
    limit = gp.Parameter(m, "limit", records=5)
    x = gp.Variable(m, "x", "positive")
    y = gp.Variable(m, "y", "positive")
    capacity = gp.Equation(m, "capacity")
    capacity[...] = x + 3 * y <= limit
    mutable = gp.Model(m, "mutable", equations=[capacity], problem="LP", sense=gp.Sense.MAX, objective=x - y)
    objectives = []
    for value in (5, 7):
        limit[...] = value
        mutable.solve()
        assert mutable.status == gp.ModelStatus.OptimalGlobal
        objectives.append(mutable.objective_value)
    return {"objectives": objectives}


if __name__ == "__main__":
    print(solve())
