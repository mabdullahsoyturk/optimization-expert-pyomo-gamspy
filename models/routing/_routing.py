"""Shared parts of the routing models: data loading, circuit constraints and subtour cuts.

CP-SAT states a tour with AddCircuit. Here a circuit is modelled with degree constraints, and subtour elimination
constraints are added in a loop: solve, look for cycles that miss the depot, cut them off, solve again.
"""

import json
from math import sqrt
from pathlib import Path

import gamspy as gp

DATA = Path(__file__).resolve().parents[2] / "data" / "routing"
MAX_CUTS = 5000
OPTIONS = gp.Options(relative_optimality_gap=0, hold_fixed_variables=True, threads=4, time_limit=600)


def load(name):
    return json.loads((DATA / name).read_text())


def load_nodes(name, count=None, skip=()):
    """{node: (x, y, demand)} for the first `count` nodes of a data file that are not in `skip`."""
    return dict([(k, v) for k, v in load(name)["nodes"].items() if k not in skip][:count])


def distances(nodes, scale=100):
    """Truncated Euclidean distances between all pairs of different nodes."""
    return {
        (i, j): int(scale * sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2))
        for i, a in nodes.items()
        for j, b in nodes.items()
        if i != j
    }


def cycles(arcs):
    """Node lists of the cycles formed by arcs with at most one successor per node."""
    successor, found = dict(arcs), []
    while successor:
        start = node = next(iter(successor))
        path = []
        while node in successor:
            path.append(node)
            node = successor.pop(node)
        if node == start:
            found.append(path)
    return found


def used_arcs(x):
    """Keys of the arc variables with value one."""
    records = x.records
    return [tuple(row) for row in records[records["level"] > 0.5].iloc[:, : x.dimension].itertuples(index=False)]


class SubtourCuts:
    """Node sets S whose subtours are forbidden; `member[s, n]` says that node n is in the s-th set.

    The two-node sets are included from the start, larger ones are added when they turn up in a solution.
    """

    def __init__(self, m, n, arcs):
        self.s = gp.Set(m, "s", records=range(MAX_CUTS), description="subtour cuts")
        self.member = gp.Set(m, "member", domain=[self.s, n], description="nodes of the subtours cut off so far")
        self.sets = []
        self.after_add = lambda: None  # called whenever sets were added
        if arcs:
            self.add([a[:2] for a in arcs])

    def add(self, subtours):
        new = [s for s in {frozenset(t) for t in subtours} if s not in self.sets]
        assert new, "a subtour was found that is already cut off"
        self.sets += new
        self.member.setRecords([(str(k), n) for k, nodes in enumerate(self.sets) for n in sorted(nodes)])
        self.after_add()


def solve_with_cuts(model, cuts, find_subtours):
    """Solve, cut off the subtours returned by find_subtours() and repeat until there are none."""
    while True:
        model.solve(options=OPTIONS)
        assert model.status == gp.ModelStatus.OptimalGlobal, model.status
        subtours = find_subtours()
        if not subtours:
            return
        cuts.add(subtours)


def solve_tsp(distance, skip=(), order=False):
    """Shortest tour over the arcs of {(i, j): distance}, without the nodes in `skip`.

    `order` adds the constraints of Miller, Tucker and Zemlin, which helps if many tours have the same length.
    """
    nodes = sorted({i for i, _ in distance} - set(skip), key=int)
    arcs = [(i, j, d) for (i, j), d in distance.items() if i not in skip and j not in skip]

    m = gp.Container()
    n = gp.Set(m, "n", records=nodes)
    i, j = gp.Alias(m, "i", n), gp.Alias(m, "j", n)
    arc = gp.Set(m, "arc", domain=[n, n], records=[a[:2] for a in arcs])
    dist = gp.Parameter(m, "dist", domain=[n, n], records=arcs)
    cuts = SubtourCuts(m, n, arcs)
    s, member = cuts.s, cuts.member

    x = gp.Variable(m, "x", type="binary", domain=[n, n], description="arc is used")
    leave = gp.Equation(m, "leave", domain=n)
    leave[n] = gp.Sum(arc[n, j], x[n, j]) == 1
    enter = gp.Equation(m, "enter", domain=n)
    enter[n] = gp.Sum(arc[i, n], x[i, n]) == 1
    subtour = gp.Equation(m, "subtour", domain=s)
    subtour[s].where[gp.Sum(member[s, n], 1)] = (
        gp.Sum(arc[i, j].where[member[s, i] & member[s, j]], x[i, j]) <= gp.Sum(member[s, n], 1) - 1
    )

    if order:
        position = gp.Variable(m, "position", type="positive", domain=n)
        position.up[n] = gp.Card(n) - 1
        follow = gp.Equation(m, "follow", domain=[n, n])
        follow[arc[i, j]].where[gp.Ord(j) > 1] = position[i] + 1 <= position[j] + gp.Card(n) * (1 - x[i, j])

    tsp = gp.Model(
        m,
        "tsp",
        equations=m.getEquations(),
        problem="MIP",
        sense="min",
        objective=gp.Sum(arc[i, j], dist[i, j] * x[i, j]),
    )

    def subtours():
        found = cycles(used_arcs(x))
        return found if len(found) > 1 else []

    solve_with_cuts(tsp, cuts, subtours)
    return round(tsp.objective_value), cycles(used_arcs(x))[0]
