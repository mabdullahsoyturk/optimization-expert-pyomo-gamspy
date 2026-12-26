"""Vehicle routing with two alternative time windows per customer (CVRPTW_CP.ipynb).

The total duration of the routes is minimized. Vehicles may wait at a customer, arcs longer than half of the longest
distance are not allowed, and travelling takes half a time unit per distance unit. The conditional constraints of CP-SAT
become big-M constraints, and the implied inequality "duration >= travel time" is added to strengthen them. The notebook
has 40 nodes and stops after 10 minutes at a solution with lower bound 0; here 10 nodes and three vehicles are used.
Nodes 2 and 3 are left out, because node 3 would have a single neighbour.
"""

import gamspy as gp
from _routing import distances, load, load_nodes
from _vrp import VehicleRouting

CAPACITY = {"0": 45, "1": 60, "2": 50}
SKIP = ("2", "3")
HORIZON, MAX_START, MAX_DURATION, SPEED = 1500, 1000, 500, 0.5


def solve():
    longest = max(distances(load_nodes("cvrptw.json", 10, SKIP)).values())
    vrp = VehicleRouting("cvrptw.json", 10, CAPACITY, max_arc=longest / 2, skip=SKIP)
    vrp.every_node_is_visited()
    vrp.capacity_limit(CAPACITY)
    m, n, c, x, assign, used, depot = vrp.m, vrp.n, vrp.c, vrp.x, vrp.assign, vrp.used, vrp.depot
    i, j = m["i"], m["j"]
    customers = [k for k in vrp.nodes if k != depot]
    customer = gp.Set(m, "customer", domain=n, records=customers)
    windows = load("cvrptw.json")["windows"]
    w = gp.Set(m, "w", records=["w1", "w2"], description="time windows")
    opening = gp.Parameter(
        m, "opening", domain=[n, w], records=[(k, f"w{q + 1}", windows[k][q][0]) for k in customers for q in (0, 1)]
    )
    closing = gp.Parameter(
        m, "closing", domain=[n, w], records=[(k, f"w{q + 1}", windows[k][q][1]) for k in customers for q in (0, 1)]
    )
    travel = gp.Parameter(m, "travel", domain=[n, n], description="travel time")
    travel[i, j] = gp.math.floor(SPEED * vrp.dist[i, j])

    once = gp.Equation(m, "once", domain=n)
    once[customer[n]] = gp.Sum(c, assign[n, c]) == 1

    arrive = gp.Variable(m, "arrive", type="positive", domain=n, description="arrival time")
    arrive.up[n] = HORIZON
    window = gp.Variable(m, "window", type="binary", domain=[n, w], description="time window is chosen")
    start = gp.Variable(m, "start_car", type="positive", domain=c, description="start time of the route")
    duration = gp.Variable(m, "duration", type="positive", domain=c, description="duration of the route")

    one_window = gp.Equation(m, "one_window", domain=n)
    one_window[customer[n]] = gp.Sum(w, window[n, w]) == 1
    not_before = gp.Equation(m, "not_before", domain=n)
    not_before[customer[n]] = arrive[n] >= gp.Sum(w, opening[n, w] * window[n, w])
    not_after = gp.Equation(m, "not_after", domain=n)
    not_after[customer[n]] = arrive[n] <= gp.Sum(w, closing[n, w] * window[n, w])

    at_least_travel = gp.Equation(m, "at_least_travel", domain=c, description="implied, strengthens the relaxation")
    at_least_travel[c] = duration[c] >= gp.Sum(vrp.arc[i, j], travel[i, j] * x[i, j, c])
    start_limit = gp.Equation(m, "start_limit", domain=c)
    start_limit[c] = start[c] <= MAX_START * used[c]
    duration_limit = gp.Equation(m, "duration_limit", domain=c)
    duration_limit[c] = duration[c] <= MAX_DURATION * used[c]

    between = gp.Set(m, "between", domain=[n, n], description="allowed arcs between customers")
    between[i, j] = vrp.arc[i, j] & customer[i] & customer[j]
    big = HORIZON + MAX_DURATION
    follow = gp.Equation(m, "follow", domain=[n, n])
    follow[between[i, j]] = arrive[j] >= arrive[i] + travel[i, j] - big * (1 - gp.Sum(c, x[i, j, c]))
    first_low = gp.Equation(m, "first_low", domain=[n, c])
    first_low[n, c].where[vrp.arc[depot, n]] = arrive[n] >= start[c] + travel[depot, n] - big * (1 - x[depot, n, c])
    first_high = gp.Equation(m, "first_high", domain=[n, c])
    first_high[n, c].where[vrp.arc[depot, n]] = arrive[n] <= start[c] + travel[depot, n] + big * (1 - x[depot, n, c])
    last_low = gp.Equation(m, "last_low", domain=[n, c])
    last_low[n, c].where[vrp.arc[n, depot]] = start[c] + duration[c] >= (
        arrive[n] + travel[n, depot] - big * (1 - x[n, depot, c])
    )
    last_high = gp.Equation(m, "last_high", domain=[n, c])
    last_high[n, c].where[vrp.arc[n, depot]] = start[c] + duration[c] <= (
        arrive[n] + travel[n, depot] + big * (1 - x[n, depot, c])
    )

    result = vrp.minimize(gp.Sum(c, duration[c]))
    return result | {"duration": duration.toDict(), "start": start.toDict(), "arrive": arrive.toDict()}


if __name__ == "__main__":
    print(solve())
