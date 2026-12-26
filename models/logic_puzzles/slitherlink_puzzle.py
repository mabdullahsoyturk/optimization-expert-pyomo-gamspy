"""Slitherlink: one loop along grid lines, clues count its edges around a cell (slitherlink_puzzle.py).

Upstream uses directed arcs and a circuit constraint; here the loop consists of undirected edges, and subtours are
cut off until one loop is left. Every field is inside or outside the loop, and an edge is drawn exactly between fields
of different kind; these redundant equations help the solver. Upstream solves a puzzle of 30 x 45 cells, which takes
the cut loop too long; the 20 x 30 puzzle used here is one of the upstream test files.
"""

from pathlib import Path

import gamspy as gp

DATA = Path(__file__).resolve().parents[2] / "data" / "slitherlink_30x20.txt"


def loops(edges):
    """The loops formed by `edges`, each as (dots, edge names)."""
    at = {}
    for name, (a, b) in edges.items():
        at.setdefault(a, []).append((name, b))
        at.setdefault(b, []).append((name, a))
    found, seen = [], set()
    for start in at:
        if start in seen:
            continue
        stack, dots, component = [start], set(), set()
        while stack:
            node = stack.pop()
            if node not in seen:
                seen.add(node)
                dots.add(node)
                component |= {name for name, _ in at[node]}
                stack += [other for _, other in at[node]]
        found.append((dots, component))
    return found


def solve():
    puzzle = DATA.read_text().split()
    height, width = len(puzzle), len(puzzle[0])
    edges = {f"h{a}_{b}": ((a, b), (a, b + 1)) for a in range(height + 1) for b in range(width)}
    edges |= {f"v{a}_{b}": ((a, b), (a + 1, b)) for a in range(height) for b in range(width + 1)}
    clues = {(a, b): int(s) for a, row in enumerate(puzzle) for b, s in enumerate(row) if s != "."}

    m = gp.Container()
    e = gp.Set(m, "e", records=list(edges), description="edges")
    n = gp.Set(m, "n", records=[f"n{a}_{b}" for a in range(height + 1) for b in range(width + 1)], description="dots")
    c = gp.Set(m, "c", records=[f"c{a}_{b}" for a, b in clues], description="cells with a clue")
    k = gp.Set(m, "k", records=[f"k{i}" for i in range(5000)], description="subtours")
    ends = gp.Set(
        m, "ends", domain=[n, e], records=[(f"n{a}_{b}", name) for name, dots in edges.items() for a, b in dots]
    )
    around = gp.Set(
        m,
        "around",
        domain=[c, e],
        records=[
            (f"c{a}_{b}", name)
            for a, b in clues
            for name in (f"h{a}_{b}", f"h{a + 1}_{b}", f"v{a}_{b}", f"v{a}_{b + 1}")
        ],
    )
    clue = gp.Parameter(m, "clue", domain=c, records=[(f"c{a}_{b}", v) for (a, b), v in clues.items()])
    inside = gp.Set(m, "inside", domain=[k, n], description="dots of subtour k")
    border = gp.Set(m, "border", domain=[k, e], description="edges between a dot of subtour k and another dot")

    fields = [(a, b) for a in range(-1, height + 1) for b in range(-1, width + 1)]
    f = gp.Set(m, "f", records=[f"f{a}_{b}" for a, b in fields], description="cells and a rim around them")
    f2 = gp.Alias(m, "f2", f)
    rim = gp.Set(m, "rim", domain=f, records=[f"f{a}_{b}" for a, b in fields if a in (-1, height) or b in (-1, width)])
    sides = [(f"f{a + da}_{b}", f"h{a}_{b}") for a in range(height + 1) for b in range(width) for da in (-1, 0)]
    sides += [(f"f{a}_{b + db}", f"v{a}_{b}") for a in range(height) for b in range(width + 1) for db in (-1, 0)]
    side = gp.Set(m, "side", domain=[f, e], records=sides, description="fields on both sides of an edge")

    draw = gp.Variable(m, "draw", "binary", e)
    visit = gp.Variable(m, "visit", "binary", n)
    degree = gp.Equation(m, "degree", domain=n)
    degree[n] = gp.Sum(ends[n, e], draw[e]) == 2 * visit[n]
    count = gp.Equation(m, "count", domain=c)
    count[c] = gp.Sum(around[c, e], draw[e]) == clue[c]
    subtour = gp.Equation(m, "subtour", domain=[k, n], description="a loop through a dot of subtour k must leave it")
    subtour[inside[k, n]] = gp.Sum(border[k, e], draw[e]) >= 2 * visit[n]

    within = gp.Variable(m, "within", "binary", f, description="field lies inside the loop")
    within.fx[rim] = 0
    different = gp.Equation(m, "different", domain=[f, e])
    different[f, e].where[side[f, e]] = draw[e] >= 2 * within[f] - gp.Sum(side[f2, e], within[f2])
    not_both_out = gp.Equation(m, "not_both_out", domain=e)
    not_both_out[e] = draw[e] <= gp.Sum(side[f, e], within[f])
    not_both_in = gp.Equation(m, "not_both_in", domain=e)
    not_both_in[e] = draw[e] <= 2 - gp.Sum(side[f, e], within[f])

    slitherlink = gp.Model(m, "slitherlink", equations=m.getEquations(), problem="MIP", sense=gp.Sense.FEASIBILITY)
    cuts = []
    while True:
        slitherlink.solve(options=gp.Options(threads=4))
        assert slitherlink.status in (gp.ModelStatus.OptimalGlobal, gp.ModelStatus.Integer)
        found = loops({name: edges[name] for name, level in draw.toDict().items() if level > 0.5})
        if len(found) == 1:
            return {"edges": len(found[0][1]), "loop": sorted(found[0][1])}
        cuts += [dots for dots, _ in found]
        # The cut is valid because some clue lies away from the subtour, so the loop has a dot outside.
        for dots in cuts:
            assert any(v and not dots & {(a, b), (a + 1, b), (a, b + 1), (a + 1, b + 1)} for (a, b), v in clues.items())
        inside.setRecords([(f"k{i}", f"n{a}_{b}") for i, dots in enumerate(cuts) for a, b in dots])
        border.setRecords(
            [
                (f"k{i}", name)
                for i, dots in enumerate(cuts)
                for name, (a, b) in edges.items()
                if (a in dots) != (b in dots)
            ]
        )


if __name__ == "__main__":
    print(solve())
