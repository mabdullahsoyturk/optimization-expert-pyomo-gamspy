"""Replenishment with an express and a regular supplier, both with minimum orders (inventory.py)."""

import gamspy as gp


def solve():
    m = gp.Container()
    t = gp.Set(m, "t", records=range(1, 6), description="periods")
    s = gp.Set(m, "s", records=["express", "regular"], description="suppliers; regular orders arrive one period later")
    demand = gp.Parameter(m, "demand", domain=t, records=[(1, 8), (2, 22), (3, 9), (4, 23), (5, 12)])
    low = gp.Parameter(m, "low", domain=s, records=[("express", 5), ("regular", 12)], description="minimum order")
    high = gp.Parameter(m, "high", domain=s, records=[("express", 20), ("regular", 30)])
    unit = gp.Parameter(m, "unit", domain=s, records=[("express", 8), ("regular", 5)], description="cost per unit")
    fixed = gp.Parameter(m, "fixed", domain=s, records=[("express", 20), ("regular", 55)], description="cost per order")
    order = gp.Variable(m, "order", "integer", [s, t])
    placed = gp.Variable(m, "placed", "binary", [s, t])
    stock = gp.Variable(m, "stock", "integer", t)
    order.up[s, t] = high[s]
    stock.up[t] = 35
    most = gp.Equation(m, "most", domain=[s, t])
    most[s, t] = order[s, t] <= high[s] * placed[s, t]
    least = gp.Equation(m, "least", domain=[s, t])
    least[s, t] = order[s, t] >= low[s] * placed[s, t]
    balance = gp.Equation(m, "balance", domain=t)
    balance[t] = (
        stock[t]
        == stock[t.lag(1)] + gp.Number(9).where[t.first] + order["express", t] + order["regular", t.lag(1)] - demand[t]
    )
    inventory = gp.Model(
        m,
        "inventory",
        equations=m.getEquations(),
        problem="MIP",
        sense=gp.Sense.MIN,
        objective=gp.Sum((s, t), unit[s] * order[s, t] + fixed[s] * placed[s, t]) + gp.Sum(t, stock[t]),
    )
    inventory.solve(options=gp.Options(relative_optimality_gap=0))
    assert inventory.status == gp.ModelStatus.OptimalGlobal
    return {"objective": inventory.objective_value}


if __name__ == "__main__":
    print(solve())
