"""Supplying the nodes of a tree at least cost before and after links are cut (Graph-Island.ipynb).

Every island of the network needs its own supply. Supply costs grow with the node number and served demand is worth 100.
The second solve removes the six links that the random selection of the notebook picked in its saved run.
"""

import gamspy as gp
from _graphs import binomial_tree

DEMAND_VALUE = 100
REMOVED = [(41, 43), (31, 32), (21, 23), (13, 14), (29, 31), (29, 30)]


def solve():
    edges = binomial_tree(6)
    m = gp.Container()
    i = gp.Set(m, "i", records=range(1, 65), description="nodes")
    j = gp.Alias(m, "j", i)
    arc = gp.Set(m, "arc", domain=[i, i], records=edges + [(b, a) for a, b in edges])
    cut = gp.Set(m, "cut", domain=[i, i], records=REMOVED + [(b, a) for a, b in REMOVED])
    flow = gp.Variable(m, "flow", type="positive", domain=[i, i])
    flow.up[i, j] = 1
    supply = gp.Variable(m, "supply", type="positive", domain=i)
    supply.up[i] = 1
    demand = gp.Variable(m, "demand", type="positive", domain=i, description="served share of the demand")
    demand.up[i] = 1

    balance = gp.Equation(m, "balance", domain=i)
    balance[i] = supply[i] - demand[i] / gp.Card(i) == gp.Sum(arc[i, j], flow[i, j] - flow[j, i])
    model = gp.Model(
        m,
        "island",
        equations=[balance],
        problem="LP",
        sense="min",
        objective=gp.Sum(i, (gp.Ord(i) + 1) * supply[i] - DEMAND_VALUE * demand[i]),
    )

    def run():
        model.solve()
        assert model.status == gp.ModelStatus.OptimalGlobal
        return model.objective_value

    objective = run()
    flow.fx[i, j].where[cut[i, j]] = 0
    objective_cut = run()
    suppliers = {int(n): v for n, v in supply.toDict().items() if v > 1e-9}
    return {"objective": objective, "objective_cut": objective_cut, "suppliers_cut": suppliers}


if __name__ == "__main__":
    print(solve())
