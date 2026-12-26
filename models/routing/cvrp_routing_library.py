"""Capacitated vehicle routing with four equal vehicles (CVRP_log.ipynb).

The notebook uses the local search of the OR-Tools routing library. Here the problem is an exact two-index MIP in which
the load on the arcs excludes subtours.
"""

import gamspy as gp

DISTANCE = [
    [0, 548, 776, 696, 582, 274, 502, 194, 308, 194, 536, 502, 388, 354, 468, 776, 662],
    [548, 0, 684, 308, 194, 502, 730, 354, 696, 742, 1084, 594, 480, 674, 1016, 868, 1210],
    [776, 684, 0, 992, 878, 502, 274, 810, 468, 742, 400, 1278, 1164, 1130, 788, 1552, 754],
    [696, 308, 992, 0, 114, 650, 878, 502, 844, 890, 1232, 514, 628, 822, 1164, 560, 1358],
    [582, 194, 878, 114, 0, 536, 764, 388, 730, 776, 1118, 400, 514, 708, 1050, 674, 1244],
    [274, 502, 502, 650, 536, 0, 228, 308, 194, 240, 582, 776, 662, 628, 514, 1050, 708],
    [502, 730, 274, 878, 764, 228, 0, 536, 194, 468, 354, 1004, 890, 856, 514, 1278, 480],
    [194, 354, 810, 502, 388, 308, 536, 0, 342, 388, 730, 468, 354, 320, 662, 742, 856],
    [308, 696, 468, 844, 730, 194, 194, 342, 0, 274, 388, 810, 696, 662, 320, 1084, 514],
    [194, 742, 742, 890, 776, 240, 468, 388, 274, 0, 342, 536, 422, 388, 274, 810, 468],
    [536, 1084, 400, 1232, 1118, 582, 354, 730, 388, 342, 0, 878, 764, 730, 388, 1152, 354],
    [502, 594, 1278, 514, 400, 776, 1004, 468, 810, 536, 878, 0, 114, 308, 650, 274, 844],
    [388, 480, 1164, 628, 514, 662, 890, 354, 696, 422, 764, 114, 0, 194, 536, 388, 730],
    [354, 674, 1130, 822, 708, 628, 856, 320, 662, 388, 730, 308, 194, 0, 342, 422, 536],
    [468, 1016, 788, 1164, 1050, 514, 514, 662, 320, 274, 388, 650, 536, 342, 0, 764, 194],
    [776, 868, 1552, 560, 674, 1050, 1278, 742, 1084, 810, 1152, 274, 388, 422, 764, 0, 798],
    [662, 1210, 754, 1358, 1244, 708, 480, 856, 514, 468, 354, 844, 730, 536, 194, 798, 0],
]
DEMAND = [0, 1, 1, 2, 4, 2, 4, 8, 8, 1, 2, 1, 2, 4, 4, 8, 8]
CAPACITY, VEHICLES = 15, 4


def solve():
    m = gp.Container()
    n = gp.Set(m, "n", records=range(len(DEMAND)), description="nodes, 0 is the depot")
    customer = gp.Set(m, "customer", domain=n, records=range(1, len(DEMAND)))
    i, j = gp.Alias(m, "i", n), gp.Alias(m, "j", n)
    arc = gp.Set(m, "arc", domain=[n, n], description="pairs of different nodes")
    arc[i, j] = ~i.sameAs(j)
    dist = gp.Parameter(
        m, "dist", domain=[n, n], records=[(a, b, d) for a, row in enumerate(DISTANCE) for b, d in enumerate(row)]
    )
    demand = gp.Parameter(m, "demand", domain=n, records=list(enumerate(DEMAND)))

    x = gp.Variable(m, "x", type="binary", domain=[n, n], description="arc is used by a vehicle")
    load = gp.Variable(m, "load", type="positive", domain=[n, n], description="load collected before entering j")

    enter = gp.Equation(m, "enter", domain=n)
    enter[customer[j]] = gp.Sum(arc[i, j], x[i, j]) == 1
    leave = gp.Equation(m, "leave", domain=n)
    leave[customer[i]] = gp.Sum(arc[i, j], x[i, j]) == 1
    fleet = gp.Equation(m, "fleet")
    fleet[...] = gp.Sum(j.where[customer[j]], x["0", j]) <= VEHICLES
    collect = gp.Equation(m, "collect", domain=n)
    collect[customer[j]] = gp.Sum(arc[j, i], load[j, i]) == gp.Sum(arc[i, j], load[i, j]) + demand[j]
    load_low = gp.Equation(m, "load_low", domain=[n, n])
    load_low[arc[i, j]] = load[i, j] >= demand[i] * x[i, j]
    load_high = gp.Equation(m, "load_high", domain=[n, n])
    load_high[arc[i, j]] = load[i, j] <= (CAPACITY - demand[j]) * x[i, j]

    vrp = gp.Model(
        m,
        "vrp",
        equations=m.getEquations(),
        problem="MIP",
        sense="min",
        objective=gp.Sum(arc[i, j], dist[i, j] * x[i, j]),
    )
    vrp.solve(options=gp.Options(relative_optimality_gap=0, threads=4))
    assert vrp.status == gp.ModelStatus.OptimalGlobal
    successor = {a: b for a, b in x.toDict() if x.toDict()[a, b] > 0.5 and a != "0"}
    routes = []
    for (a, b), v in x.toDict().items():
        if a == "0" and v > 0.5:
            route = [a, b]
            while route[-1] != "0":
                route.append(successor[route[-1]])
            routes.append(route)
    return {"objective": round(vrp.objective_value), "routes": routes}


if __name__ == "__main__":
    print(solve())
