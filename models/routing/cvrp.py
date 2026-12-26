"""Capacitated vehicle routing with a heterogeneous fleet (CVRP_CP.ipynb, CP_VRP.ipynb).

The two notebooks are identical. AddCircuit is replaced by degree constraints and subtour cuts per vehicle. The
notebook has 30 nodes and is stopped after 90 seconds without a proof of optimality; here the first 14 nodes and
smaller vehicles are used so that the optimum is proven.
"""

from _vrp import VehicleRouting

CAPACITY = {"0": 50, "1": 45, "2": 15, "3": 35}


def solve():
    vrp = VehicleRouting("cvrp.json", 14, CAPACITY)
    vrp.every_node_is_visited()
    vrp.capacity_limit(CAPACITY)
    return vrp.minimize(vrp.total_distance)


if __name__ == "__main__":
    print(solve())
