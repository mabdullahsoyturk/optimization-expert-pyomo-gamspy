"""Decomposition heuristic for a travelling salesman problem with 2000 nodes (Large_TSP_CP.ipynb).

The unit square is divided into 8 x 8 cells. The first model finds a tour over the centres of the cells, the second one
the shortest path through all nodes of every cell between two given end points. The notebook solves one model per cell;
here all cells are in one model, which separates by cell.

The end points depend on the first tour, which is not unique. The ones found by the notebook are stored in the data
file. The connections between the cells found by the notebook do not always join these end points, so its picture is not
necessarily one closed tour.
"""

from itertools import combinations
from math import sqrt

import gamspy as gp
from _routing import SubtourCuts, distances, load, solve_tsp, solve_with_cuts, used_arcs

CELLS = 8


def cell_tour():
    centres = {str(CELLS * r + c): ((c + 0.5) / CELLS, (r + 0.5) / CELLS) for r in range(CELLS) for c in range(CELLS)}
    return solve_tsp(distances(centres, scale=1000), order=True)


def closed_paths(edges):
    """Node lists of the cycles formed by undirected edges with two edges per node."""
    neighbours, found = {}, []
    for a, b in edges:
        neighbours.setdefault(a, []).append(b)
        neighbours.setdefault(b, []).append(a)
    while neighbours:
        cycle, node = [], next(iter(neighbours))
        while node is not None:
            cycle.append(node)
            node = next((k for k in neighbours.pop(node) if k in neighbours), None)
        found.append(cycle)
    return found


def cell_paths(data):
    """Total length of the shortest paths through the nodes of every cell.

    The distances are symmetric, so the paths are modelled with undirected edges. A fixed edge of length 0 between the
    two end points closes every path to a cycle.
    """
    members = {}
    for node, (x, y) in enumerate(zip(data["x"], data["y"])):
        members.setdefault(CELLS * min(int(y * CELLS), CELLS - 1) + min(int(x * CELLS), CELLS - 1), []).append(node)
    closing = {tuple(sorted(pair)) for pair in data["ends"]}
    edges = []
    for nodes in members.values():
        for a, b in combinations(nodes, 2):
            d = sqrt((data["x"][a] - data["x"][b]) ** 2 + (data["y"][a] - data["y"][b]) ** 2)
            edges.append((a, b, 0 if (a, b) in closing else int(1000 * d)))
    complete = {frozenset(map(str, nodes)) for nodes in members.values()}

    m = gp.Container()
    n = gp.Set(m, "n", records=range(len(data["x"])))
    i, j = gp.Alias(m, "i", n), gp.Alias(m, "j", n)
    edge = gp.Set(m, "edge", domain=[n, n], records=[e[:2] for e in edges])
    dist = gp.Parameter(m, "dist", domain=[n, n], records=edges)
    cuts = SubtourCuts(m, n, [])
    s, member = cuts.s, cuts.member
    inside = gp.Set(m, "inside", domain=[s, n, n], description="edges within a set of nodes")

    x = gp.Variable(m, "x", type="binary", domain=[n, n], description="edge is used")
    for a, b in closing:
        x.fx[str(a), str(b)] = 1
    degree = gp.Equation(m, "degree", domain=n)
    degree[n] = gp.Sum(edge[n, j], x[n, j]) + gp.Sum(edge[i, n], x[i, n]) == 2
    subtour = gp.Equation(m, "subtour", domain=s)
    subtour[s].where[gp.Sum(member[s, n], 1)] = gp.Sum(inside[s, i, j], x[i, j]) <= gp.Sum(member[s, n], 1) - 1

    model = gp.Model(
        m,
        "paths",
        equations=m.getEquations(),
        problem="MIP",
        sense="min",
        objective=gp.Sum(edge[i, j], dist[i, j] * x[i, j]),
    )
    done = gp.Set(m, "done", domain=n, description="nodes of cells whose path is final")

    def subtours():
        found = closed_paths(used_arcs(x))
        done.setRecords([k for t in found if frozenset(t) in complete for k in t])
        x.fx[i, j].where[edge[i, j] & done[i]] = gp.math.Round(x.l[i, j])  # the cells do not depend on each other
        return [t for t in found if frozenset(t) not in complete]

    def add_edges():
        inside.setRecords(
            [(str(q), a, b) for q, nodes in enumerate(cuts.sets) for a, b in combinations(sorted(nodes, key=int), 2)]
        )

    cuts.after_add = add_edges
    solve_with_cuts(model, cuts, subtours)
    return round(model.objective_value)


def solve():
    length, tour = cell_tour()
    return {"cell_tour": length, "path_length": cell_paths(load("large_tsp.json")), "tour": tour}


if __name__ == "__main__":
    print(solve())
