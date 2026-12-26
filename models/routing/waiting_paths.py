"""Shortest paths through all sources to two destinations, with waiting times
(routing_shortest_path_waiting_CP_V3.ipynb).

Every destination has its own sources. One path per destination starts at any of its sources and visits all of them,
with a wait of up to 90 at every source, such that the arrival times at the destinations differ by at most 10.

The notebook links the arrival times of consecutive nodes on a path. Only the arrival at the destination is restricted,
so it is written here as path length plus total waiting time. The second run of the notebook sends two sources to nodes
that are no destinations and is infeasible; it is not included.
"""

import gamspy as gp
from _routing import SubtourCuts, cycles, distances, load, solve_with_cuts, used_arcs

MAX_WAIT, MAX_ARRIVAL, MAX_DIFFERENCE = 90, 5000, 10


def solve():
    data = load("waiting_paths.json")
    sources = [str(k) for k in range(len(data["x"]))]
    target = {s: str(data["destination"][s]) for s in sources}
    destinations = sorted(set(target.values()))
    nodes = {s: (data["x"][k], data["y"][k]) for k, s in enumerate(sources)}
    nodes |= {d: (k / len(destinations), 1) for k, d in enumerate(destinations)}
    target |= {d: d for d in destinations}
    # leaving a destination means starting the path there, which costs nothing
    arcs = [
        (i, j, 0 if i in destinations else d)
        for (i, j), d in distances(nodes, scale=1000).items()
        if target[i] == target[j]
    ]

    m = gp.Container()
    n = gp.Set(m, "n", records=list(nodes))
    i, j = gp.Alias(m, "i", n), gp.Alias(m, "j", n)
    d = gp.Set(m, "d", domain=n, records=destinations, description="destinations")
    d2 = gp.Alias(m, "d2", d)
    arc = gp.Set(m, "arc", domain=[n, n], records=[a[:2] for a in arcs])
    group = gp.Set(m, "group", domain=[n, n], records=[(target[s], s) for s in nodes], description="nodes of a path")
    dist = gp.Parameter(m, "dist", domain=[n, n], records=arcs)
    cuts = SubtourCuts(m, n, [a for a in arcs if a[0] in sources and a[1] in sources])
    s, member = cuts.s, cuts.member

    x = gp.Variable(m, "x", type="binary", domain=[n, n], description="arc is used")
    wait = gp.Variable(m, "wait", type="integer", domain=n, description="total waiting time on the path")
    wait.up[d] = MAX_WAIT * (gp.Card(n) - gp.Card(d))
    arrival = gp.Variable(m, "arrival", type="positive", domain=n, description="arrival at the destination")
    arrival.up[d] = MAX_ARRIVAL

    leave = gp.Equation(m, "leave", domain=n)
    leave[n] = gp.Sum(arc[n, j], x[n, j]) == 1
    enter = gp.Equation(m, "enter", domain=n)
    enter[n] = gp.Sum(arc[i, n], x[i, n]) == 1
    max_wait = gp.Equation(m, "max_wait", domain=n)
    max_wait[d] = wait[d] <= MAX_WAIT * (gp.Sum(group[d, i], 1) - 1)
    define_arrival = gp.Equation(m, "define_arrival", domain=n)
    define_arrival[d] = arrival[d] == gp.Sum(arc[i, j].where[group[d, j]], dist[i, j] * x[i, j]) + wait[d]
    together = gp.Equation(m, "together", domain=[n, n])
    together[d, d2].where[~d.sameAs(d2)] = arrival[d] - arrival[d2] <= MAX_DIFFERENCE
    subtour = gp.Equation(m, "subtour", domain=s)
    subtour[s].where[gp.Sum(member[s, n], 1)] = (
        gp.Sum(arc[i, j].where[member[s, i] & member[s, j]], x[i, j]) <= gp.Sum(member[s, n], 1) - 1
    )

    model = gp.Model(
        m,
        "waiting",
        equations=m.getEquations(),
        problem="MIP",
        sense="min",
        objective=gp.Sum(arc[i, j], dist[i, j] * x[i, j]),
    )
    solve_with_cuts(model, cuts, lambda: [t for t in cycles(used_arcs(x)) if not any(k in destinations for k in t)])
    paths = {}
    for cycle in cycles(used_arcs(x)):
        at = next(k for k, node in enumerate(cycle) if node in destinations)
        paths[cycle[at]] = cycle[at + 1 :] + cycle[: at + 1]
    levels = {k: v for k, v in arrival.toDict().items() if k in destinations}
    return {"objective": round(model.objective_value), "paths": paths, "arrival": levels}


if __name__ == "__main__":
    print(solve())
