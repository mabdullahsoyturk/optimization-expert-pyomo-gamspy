"""One gift per person with the largest total happiness within a budget (Gift-Christmas.ipynb)."""

import gamspy as gp

PEOPLE = ["Alice", "Bob", "Carol", "Dave", "Eve"]
COST = {"Book": 10, "Toy": 20, "Chocolate": 5, "Wine": 15, "Flowers": 7}
HAPPINESS = {
    "Book": [3, 2, 5, 1, 4],
    "Toy": [5, 2, 4, 3, 1],
    "Chocolate": [1, 3, 4, 5, 2],
    "Wine": [2, 5, 3, 4, 1],
    "Flowers": [4, 3, 1, 2, 5],
}
BUDGET = 50


def solve():
    m = gp.Container()
    p = gp.Set(m, "p", records=PEOPLE)
    g = gp.Set(m, "g", records=list(COST), description="gifts")
    cost = gp.Parameter(m, "cost", domain=g, records=list(COST.items()))
    happiness = gp.Parameter(
        m, "happiness", domain=[p, g], records=[(a, b, v) for b, row in HAPPINESS.items() for a, v in zip(PEOPLE, row)]
    )
    x = gp.Variable(m, "x", type="binary", domain=[p, g])
    budget = gp.Equation(m, "budget")
    budget[...] = gp.Sum([p, g], cost[g] * x[p, g]) <= BUDGET
    one = gp.Equation(m, "one", domain=p)
    one[p] = gp.Sum(g, x[p, g]) == 1
    model = gp.Model(
        m,
        "gifts",
        equations=m.getEquations(),
        problem="MIP",
        sense="max",
        objective=gp.Sum([p, g], happiness[p, g] * x[p, g]),
    )
    model.solve(options=gp.Options(relative_optimality_gap=0))
    assert model.status == gp.ModelStatus.OptimalGlobal
    return {
        "objective": round(model.objective_value, 6),
        "gift": {a: b for (a, b), v in x.toDict().items() if v > 0.5},
    }


if __name__ == "__main__":
    print(solve())
