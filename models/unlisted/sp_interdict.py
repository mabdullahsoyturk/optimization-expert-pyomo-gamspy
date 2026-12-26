"""Shortest path interdiction: attack arcs to make a shortest path as long as possible (sp_interdict.py).

The attacker solves the dual of the shortest path problem with a binary per arc; the path is then found by a min-cost
flow in which attacked arcs carry a penalty. The data are sample_nodes_data.csv and sample_arcs_data.csv.
"""

import gamspy as gp

SUPPLY_DEMAND = {"Start": -1, "B": 0, "C": 0, "D": 0, "End": 1}
ARCS = [("Start", "B", 10), ("Start", "C", 2), ("C", "B", 2), ("B", "End", 1), ("C", "D", 7), ("D", "End", 8)]


def solve():
    most = len(SUPPLY_DEMAND) * max(c for *_, c in ARCS)
    big = 2 * most + 1
    m = gp.Container()
    n = gp.Set(m, "n", records=list(SUPPLY_DEMAND), description="nodes")
    i, j = gp.Alias(m, "i", n), gp.Alias(m, "j", n)
    demand = gp.Parameter(m, "demand", domain=n, records=list(SUPPLY_DEMAND.items()), description="supply is negative")
    cost = gp.Parameter(m, "cost", domain=[i, j], records=ARCS)
    arc = gp.Set(m, "arc", domain=[i, j], records=[a[:2] for a in ARCS], description="every arc can be attacked")
    budget = gp.Parameter(m, "budget", description="number of attacks")

    rho = gp.Variable(m, "rho", domain=n, description="node price")
    x = gp.Variable(m, "x", "binary", [i, j], description="arc is attacked")
    price = gp.Equation(m, "price", domain=[i, j])
    price[arc[i, j]] = rho[j] - rho[i] <= cost[i, j] + big * x[i, j]
    unserved = gp.Equation(m, "unserved", domain=n)
    unserved[n].where[demand[n] != 0] = gp.math.sign(demand[n]) * rho[n] <= most
    limit = gp.Equation(m, "limit")
    limit[...] = gp.Sum(arc, x[arc]) <= budget
    attacker = gp.Model(
        m,
        "attacker",
        equations=[price, unserved, limit],
        problem="MIP",
        sense=gp.Sense.MAX,
        objective=gp.Sum(n, demand[n] * rho[n]),
    )

    attacked = gp.Parameter(m, "attacked", domain=[i, j])
    y = gp.Variable(m, "y", "positive", [i, j])
    missing = gp.Variable(m, "missing", "positive", n, description="supply or demand that is not served")
    balance = gp.Equation(m, "balance", domain=n)
    balance[n] = (
        gp.Sum(arc[i, n], y[i, n]) - gp.Sum(arc[n, j], y[n, j]) == demand[n] - gp.math.sign(demand[n]) * missing[n]
    )
    defender = gp.Model(
        m,
        "defender",
        equations=[balance],
        problem="LP",
        sense=gp.Sense.MIN,
        objective=gp.Sum(arc, (cost[arc] + big * attacked[arc]) * y[arc]) + most * gp.Sum(n, missing[n]),
    )
    results = {}
    for attacks in (0, 1, 2):
        budget[...] = attacks
        attacker.solve(options=gp.Options(relative_optimality_gap=0))
        assert attacker.status == gp.ModelStatus.OptimalGlobal
        attacked[arc] = gp.math.Round(x.l[arc])
        defender.solve()
        assert defender.status == gp.ModelStatus.OptimalGlobal
        results[str(attacks)] = {"primal": defender.objective_value, "dual": attacker.objective_value}
    return results


if __name__ == "__main__":
    print(solve())
