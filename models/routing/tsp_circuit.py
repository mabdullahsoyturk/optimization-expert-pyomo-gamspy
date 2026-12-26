"""Travelling salesman tours that leave out one given node (AddCircuit_Advanced_CP.ipynb).

The first tour is on ten random points, the second on a sparse random graph. A fixed self loop in AddCircuit excludes a
node from the tour, which here means that its arcs are dropped.
"""

from _routing import distances, load, solve_tsp


def solve():
    data = load("tsp_circuit.json")
    points = {str(n): xy for n, xy in enumerate(zip(data["x"], data["y"]))}
    length, tour = solve_tsp(distances(points, scale=1000), skip={"5"})
    graph = {(str(i), str(j)): d for i, j, d in data["graph"]}
    graph_length, graph_tour = solve_tsp(graph, skip={"8"})
    return {"objective": length, "tour": tour, "objective_graph": graph_length, "tour_graph": graph_tour}


if __name__ == "__main__":
    print(solve())
