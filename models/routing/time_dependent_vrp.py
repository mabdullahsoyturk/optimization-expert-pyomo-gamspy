"""Time-dependent vehicle routing with ready times and due dates (TDCPVRP_V2.ipynb).

Travel times are 1.2 times the distance for departures up to time 299 and 0.6 times the distance from time 301 on. The
latest arrival at a customer is minimized, the way back to the depot is not limited. The conditional constraints of CP-
SAT become big-M constraints; the arrival times exclude subtours. The implied bound of the finish time by the travel and
service times of every vehicle is added to strengthen the relaxation. The notebook has 15 customers and five vehicles;
CPLEX does not prove the optimum of that MIP within ten minutes, so the first ten customers and three vehicles are used.
"""

from math import sqrt

import gamspy as gp
from _routing import OPTIONS

DATA = [  # customer, x, y, demand, ready, due, service
    (0, 50, 50, 0, 0, 1000, 0),
    (1, 90, 11, 15, 103, 582, 18),
    (2, 83, 6, 22, 63, 317, 16),
    (3, 73, 37, 10, 6, 428, 16),
    (4, 99, 70, 23, 105, 584, 11),
    (5, 100, 0, 26, 16, 390, 16),
    (6, 16, 96, 30, 47, 335, 18),
    (7, 49, 8, 14, 131, 611, 13),
    (8, 75, 33, 29, 75, 340, 10),
    (9, 49, 38, 19, 20, 512, 18),
    (10, 13, 14, 27, 102, 571, 18),
]
CAPACITY = {"c0": 102, "c1": 95, "c2": 93}
PERIODS = {"p1": (0, 299, 1.2), "p2": (301, 999, 0.6)}  # first and last departure, time per distance
DEPOT = "0"


def solve():
    travel_times = [
        (a[0], b[0], p, int(factor * sqrt((a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)))
        for a in DATA
        for b in DATA
        for p, (_, _, factor) in PERIODS.items()
        if a != b
    ]
    m = gp.Container()
    n = gp.Set(m, "n", records=[r[0] for r in DATA])
    i, j = gp.Alias(m, "i", n), gp.Alias(m, "j", n)
    customer = gp.Set(m, "customer", domain=n, records=[r[0] for r in DATA[1:]])
    c = gp.Set(m, "c", records=list(CAPACITY), description="vehicles")
    p = gp.Set(m, "p", records=list(PERIODS), description="periods of departure")
    arc = gp.Set(m, "arc", domain=[n, n], description="pairs of different nodes")
    arc[i, j] = ~i.sameAs(j)
    demand = gp.Parameter(m, "demand", domain=n, records=[(r[0], r[3]) for r in DATA])
    ready = gp.Parameter(m, "ready", domain=n, records=[(r[0], r[4]) for r in DATA])
    due = gp.Parameter(m, "due", domain=n, records=[(r[0], r[5]) for r in DATA])
    service = gp.Parameter(m, "service", domain=n, records=[(r[0], r[6]) for r in DATA])
    travel = gp.Parameter(m, "travel", domain=[n, n, p], records=travel_times)
    first = gp.Parameter(m, "first", domain=p, records=[(k, v[0]) for k, v in PERIODS.items()])
    last = gp.Parameter(m, "last", domain=p, records=[(k, v[1]) for k, v in PERIODS.items()])
    cap = gp.Parameter(m, "cap", domain=c, records=list(CAPACITY.items()))

    x = gp.Variable(m, "x", type="binary", domain=[n, n, p, c], description="vehicle drives from i to j in period p")
    assign = gp.Variable(m, "assign", type="binary", domain=[n, c], description="node is on the route")
    arrive = gp.Variable(m, "arrive", type="positive", domain=n, description="arrival time")
    arrive.lo[n], arrive.up[n] = ready[n], due[n]
    arrive.fx[DEPOT] = 0
    finish = gp.Variable(m, "finish", type="positive", description="latest arrival")

    visit = gp.Equation(m, "visit", domain=n)
    visit[customer[n]] = gp.Sum(c, assign[n, c]) == 1
    leave = gp.Equation(m, "leave", domain=[n, c])
    leave[n, c] = gp.Sum([arc[n, j], p], x[n, j, p, c]) == assign[n, c]
    enter = gp.Equation(m, "enter", domain=[n, c])
    enter[n, c] = gp.Sum([arc[i, n], p], x[i, n, p, c]) == assign[n, c]
    load = gp.Equation(m, "load", domain=c)
    load[c] = gp.Sum(n, demand[n] * assign[n, c]) <= cap[c]

    follow = gp.Equation(m, "follow", domain=[n, n, p])
    follow[arc[i, j], p].where[customer[j]] = arrive[j] >= (
        arrive[i]
        + (travel[i, j, p] + service[i]) * gp.Sum(c, x[i, j, p, c])
        - (due[i] - ready[j]) * (1 - gp.Sum(c, x[i, j, p, c]))
    )
    depart_after = gp.Equation(m, "depart_after", domain=[n, p])
    depart_after[n, p] = arrive[n] >= first[p] * gp.Sum([arc[n, j], c], x[n, j, p, c].where[customer[j]])
    depart_before = gp.Equation(m, "depart_before", domain=[n, p])
    depart_before[n, p] = (
        arrive[n]
        <= due[n]
        - (due[n] - last[p])
        * gp.Sum([arc[n, j], c], x[n, j, p, c].where[customer[j]]).where[(due[n] > last[p]) & ~n.sameAs(DEPOT)]
    )
    latest = gp.Equation(m, "latest", domain=n)
    latest[n] = arrive[n] <= finish
    workload = gp.Equation(m, "workload", domain=c, description="implied, strengthens the relaxation")
    workload[c] = finish >= gp.Sum([arc[i, j], p], ((travel[i, j, p] + service[i]) * x[i, j, p, c]).where[customer[j]])

    model = gp.Model(m, "tdvrp", equations=m.getEquations(), problem="MIP", sense="min", objective=finish)
    model.solve(options=OPTIONS)
    assert model.status == gp.ModelStatus.OptimalGlobal, model.status
    moves = sorted((c, p, i, j) for (i, j, p, c), v in x.toDict().items() if v > 0.5)
    return {"objective": round(model.objective_value), "moves": moves, "arrive": arrive.toDict()}


if __name__ == "__main__":
    print(solve())
