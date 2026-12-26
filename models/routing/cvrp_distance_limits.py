"""Vehicle routing with a distance limit per vehicle, four objectives (Comparison_Distance_Exceed_of_CVRP_CP.ipynb).

total_excess    minimize the sum of the distances above the limit
total_distance  minimize the total distance, at most 200 above the limit per vehicle
longest_route   minimize the longest route
balance         minimize twice the longest route minus the shortest one

The notebook has 50 nodes and stops after 90 seconds without a proof of optimality; here the first 12 nodes, smaller
vehicles and a limit of 100 are used. Circuits are modelled with degree constraints and subtour cuts.
"""

import gamspy as gp
from _vrp import VehicleRouting

CAPACITY = {"0": 40, "1": 45, "2": 35, "3": 25}
LIMIT = 100


def solve():
    vrp = VehicleRouting("cvrp_distance_limits.json", 12, CAPACITY)
    vrp.every_node_is_visited()
    vrp.capacity_limit(CAPACITY)
    m, c = vrp.m, vrp.c

    excess = gp.Variable(m, "excess", type="positive", domain=c, description="distance above the limit")
    excess.up[c] = 200
    longest = gp.Variable(m, "longest", type="positive", description="length of the longest route")
    shortest = gp.Variable(m, "shortest", type="positive", description="lower bound on the length of every route")

    limit = gp.Equation(m, "limit", domain=c)
    limit[c] = vrp.route_length <= LIMIT + excess[c]
    max_length = gp.Equation(m, "max_length", domain=c)
    max_length[c] = vrp.route_length <= longest
    min_length = gp.Equation(m, "min_length", domain=c)
    min_length[c] = vrp.route_length >= shortest

    special = [limit, max_length, min_length]
    vrp.common = [e for e in m.getEquations() if e.name not in {f.name for f in special}]
    variants = {
        "total_excess": (gp.Sum(c, excess[c]), [limit]),
        "total_distance": (vrp.total_distance, [limit]),
        "longest_route": (longest, [max_length]),
        "balance": (2 * longest - shortest, [max_length, min_length]),
    }
    solutions = {name: vrp.minimize(objective, extra) for name, (objective, extra) in variants.items()}
    return {name: s["objective"] for name, s in solutions.items()} | {
        "routes": {name: s["routes"] for name, s in solutions.items()}
    }


if __name__ == "__main__":
    print(solve())
