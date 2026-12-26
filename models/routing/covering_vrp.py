"""Tourist tours: TSP, vehicle routing and covering tours (CCVRP_CP.ipynb, TTP_CP.ipynb).

tsp                one tour through all 50 nodes
cvrp               vehicle routing with capacities
covering           a node may be skipped if a node within distance 12 is visited; few stops per route
covering_limited   as before, with a limit on the length of every route
covering_balanced  as before, with a limit on the difference of the route lengths

Arcs of length 70 or more are not allowed. The notebooks solve all variants with 50 nodes and time limits, without a
proof of optimality; here the variants with several vehicles use the first 14 nodes and adapted limits. In the balanced
variant the notebook states both directions of |a - b| <= limit as the same inequality, so only the excess of the
later over the earlier vehicle is limited; this is kept.
"""

import gamspy as gp
from _routing import distances, load_nodes, solve_tsp
from _vrp import VehicleRouting

DATA = "covering_vrp.json"
CAPACITY = {"0": 45, "1": 55, "2": 40, "3": 35}
MAX_ARC, COVER, MAX_STOPS, MAX_LENGTH, MAX_DIFFERENCE = 70, 12, 5, 160, 30


def solve_cvrp():
    vrp = VehicleRouting(DATA, 14, CAPACITY, max_arc=MAX_ARC)
    vrp.every_node_is_visited()
    vrp.capacity_limit(CAPACITY)
    return vrp.minimize(vrp.total_distance)


def solve_covering():
    vrp = VehicleRouting(DATA, 14, CAPACITY, max_arc=MAX_ARC)
    m, n, c, assign = vrp.m, vrp.n, vrp.c, vrp.assign
    k, c2 = gp.Alias(m, "near_node", n), gp.Alias(m, "c2", c)
    near = gp.Set(m, "near", domain=[n, n], description="k is close enough to cover n")
    near[n, k] = (vrp.dist[n, k] <= COVER) & ~n.sameAs(k)

    in_route = gp.Variable(m, "in_route", type="binary", domain=n, description="node is visited")
    length = gp.Variable(m, "length", domain=c, description="length of the route")

    cover = gp.Equation(m, "cover", domain=n)
    cover[n] = gp.Sum(c, assign[n, c]) + gp.Sum(near[n, k], in_route[k]) >= 1
    visited_upper = gp.Equation(m, "visited_upper", domain=n)
    visited_upper[n] = in_route[n] <= gp.Sum(c, assign[n, c])
    visited_lower = gp.Equation(m, "visited_lower", domain=[n, c])
    visited_lower[n, c] = assign[n, c] <= in_route[n]
    stops = gp.Equation(m, "stops", domain=c)
    stops[c] = gp.Sum(n, assign[n, c]) <= MAX_STOPS
    define_length = gp.Equation(m, "define_length", domain=c)
    define_length[c] = length[c] == vrp.route_length
    max_length = gp.Equation(m, "max_length", domain=c)
    max_length[c] = length[c] <= MAX_LENGTH
    balance = gp.Equation(m, "balance", domain=[c, c])
    balance[c, c2].where[gp.Ord(c) > gp.Ord(c2)] = length[c] - length[c2] <= MAX_DIFFERENCE

    vrp.common = [e for e in m.getEquations() if e.name not in ("max_length", "balance")]
    return {
        "covering": vrp.minimize(vrp.total_distance),
        "covering_limited": vrp.minimize(vrp.total_distance, [max_length]),
        "covering_balanced": vrp.minimize(vrp.total_distance, [balance]),
    }


def solve():
    all_arcs = {a: d for a, d in distances(load_nodes(DATA)).items() if d < MAX_ARC}
    length, tour = solve_tsp(all_arcs)
    solutions = {"cvrp": solve_cvrp()} | solve_covering()
    routes = {name: s["routes"] for name, s in solutions.items()}
    return {"tsp": length} | {name: s["objective"] for name, s in solutions.items()} | {"tour": tour, "routes": routes}


if __name__ == "__main__":
    print(solve())
