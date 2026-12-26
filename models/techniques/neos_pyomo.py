"""Small knapsack that upstream sends to the NEOS server (NEOS Pyomo.ipynb).

The notebook first defines the objective 3 x1 + 4 x2 + ... and then replaces it by -x1 - x2, which is what counts.
GAMSPy can use NEOS as well, with solve(backend="neos", client=gp.NeosClient(email=...)); here it is solved locally.
"""

import gamspy as gp


def solve():
    m = gp.Container()
    i = gp.Set(m, "i", records=[f"x{k}" for k in range(1, 6)])
    weight = gp.Parameter(m, "weight", domain=i, records=list(zip(i.toList(), [2, 3, 4, 5, 9])))
    cost = gp.Parameter(m, "cost", domain=i, records=[("x1", -1), ("x2", -1)])
    x = gp.Variable(m, "x", "binary", i)
    capacity = gp.Equation(m, "capacity")
    capacity[...] = gp.Sum(i, weight[i] * x[i]) <= 20
    knapsack = gp.Model(
        m,
        "knapsack",
        equations=[capacity],
        problem="MIP",
        sense=gp.Sense.MIN,
        objective=gp.Sum(i, cost[i] * x[i]),
    )
    knapsack.solve(options=gp.Options(relative_optimality_gap=0))
    assert knapsack.status == gp.ModelStatus.OptimalGlobal
    level = x.toDict()
    return {"objective": knapsack.objective_value, "x1": level["x1"], "x2": level["x2"]}


if __name__ == "__main__":
    print(solve())
