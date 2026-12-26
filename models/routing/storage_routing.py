"""Picking orders in a warehouse (storage_routing.ipynb).

The first model finds the shortest round trip from node 1 through all pick locations; other nodes may be skipped. The
second one adds the order in which two pairs of locations are visited. It requires different positions for all nodes and
no position above the number of visited nodes, which forces the tour through all 80 nodes. This is kept, although the
notebook text does not mention it.
"""

from math import hypot

import gamspy as gp
from _routing import OPTIONS, SubtourCuts, cycles, solve_with_cuts, used_arcs

X, Y = [1, 2, 4, 5, 7, 8, 10, 11], range(10)
PICKS = [76, 4, 31, 11, 67, 24, 43, 61, 29, 45]
ORDER = [("45", "31"), ("4", "29")]
DEPOT = "1"


def warehouse():
    """Positions of the nodes and the moves along the aisles, with truncated lengths."""
    position = {str(k + 1): xy for k, xy in enumerate((x, y) for x in X for y in Y)}
    moves = []
    for a, (x1, y1) in position.items():
        for b, (x2, y2) in position.items():
            along = x1 == x2 and abs(y1 - y2) == 1
            end = abs(X.index(x1) - X.index(x2)) == 1 and y1 == y2 and y1 in (min(Y), max(Y))
            across = abs(x1 - x2) == 2 and y1 == y2
            if along or end or across:
                moves.append((a, b, int(hypot(x1 - x2, y1 - y2))))
    return position, moves


def solve():
    position, moves = warehouse()
    m = gp.Container()
    n = gp.Set(m, "n", records=list(position))
    i, j, k = (gp.Alias(m, name, n) for name in "ijk")
    arc = gp.Set(m, "arc", domain=[n, n], records=[a[:2] for a in moves])
    before = gp.Set(m, "before", domain=[n, n], records=ORDER)
    dist = gp.Parameter(m, "dist", domain=[n, n], records=moves)
    cuts = SubtourCuts(m, n, [a for a in moves if DEPOT not in a[:2]])
    s, member = cuts.s, cuts.member

    x = gp.Variable(m, "x", type="binary", domain=[n, n], description="arc is used")
    select = gp.Variable(m, "select", type="binary", domain=n, description="node is visited")
    for node in [DEPOT, *map(str, PICKS)]:
        select.lo[node] = 1

    leave = gp.Equation(m, "leave", domain=n)
    leave[n] = gp.Sum(arc[n, j], x[n, j]) == select[n]
    enter = gp.Equation(m, "enter", domain=n)
    enter[n] = gp.Sum(arc[i, n], x[i, n]) == select[n]
    subtour = gp.Equation(m, "subtour", domain=[s, n])
    subtour[s, k].where[member[s, k]] = (
        gp.Sum(arc[i, j].where[member[s, i] & member[s, j]], x[i, j]) <= gp.Sum(member[s, i], select[i]) - select[k]
    )
    tour_length = gp.Sum(arc[i, j], dist[i, j] * x[i, j])

    def subtours():
        return [t for t in cycles(used_arcs(x)) if DEPOT not in t]

    def tour():
        cycle = next(t for t in cycles(used_arcs(x)) if DEPOT in t)
        return cycle[cycle.index(DEPOT) :] + cycle[: cycle.index(DEPOT)]

    picking = gp.Model(m, "picking", equations=m.getEquations(), problem="MIP", sense="min", objective=tour_length)
    solve_with_cuts(picking, cuts, subtours)
    result = {"objective": round(picking.objective_value), "tour": tour()}

    visit = gp.Variable(m, "visit", type="positive", domain=n, description="position on the tour")
    visit.lo[n], visit.up[n] = 1, gp.Card(n)
    visit.fx[DEPOT] = 1
    all_nodes = gp.Equation(m, "all_nodes", description="different positions up to the number of visited nodes")
    all_nodes[...] = gp.Sum(n, select[n]) == gp.Card(n)
    follow = gp.Equation(m, "follow", domain=[n, n])
    follow[arc[i, j]].where[~j.sameAs(DEPOT)] = visit[i] + 1 <= visit[j] + gp.Card(n) * (1 - x[i, j])
    precedence = gp.Equation(m, "precedence", domain=[n, n])
    precedence[before[i, j]] = visit[i] + 1 <= visit[j]
    ordered = gp.Model(m, "ordered", equations=m.getEquations(), problem="MIP", sense="min", objective=tour_length)
    ordered.solve(options=OPTIONS)
    assert ordered.status == gp.ModelStatus.OptimalGlobal, ordered.status
    return result | {
        "objective_ordered": round(ordered.objective_value),
        "nodes_ordered": len(tour()),
        "tour_ordered": tour(),
    }


if __name__ == "__main__":
    print(solve())
