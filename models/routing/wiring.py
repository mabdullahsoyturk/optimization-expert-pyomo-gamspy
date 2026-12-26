"""Wiring three pairs of terminals on a board (VRP_Circuit_CP_Wiring.ipynb, VRP_Circuit_CP_Wiring_nocross.ipynb).

Every wire is a path on a grid with diagonal steps, wires do not share nodes, and the total length is minimal. The
second notebook moves one terminal. It also prepares constraints against wires that cross on the diagonals of a grid
cell, but has them commented out; objective_no_crossing is the model with these constraints. CP-SAT closes every path to
a circuit with a fixed arc, here a path starts at one terminal and ends at the other one.
"""

from math import hypot

import gamspy as gp
from _routing import SubtourCuts, cycles, solve_with_cuts, used_arcs

ROWS, COLUMNS = 11, 14
BANNED = {104, 105, 106, 107, 108, 91, 92, 93, 94, 78, 79, 80, 65, 66, 52, 122}
WIRES = {"0": (72, 139), "1": (89, 110), "2": (46, 96)}
LONGER_WIRES = {"0": (72, 139), "1": (89, 152), "2": (46, 96)}


def solve_wiring(wires, no_crossing=False):
    xy = {r * COLUMNS + c + 1: (c, r) for r in range(ROWS) for c in range(COLUMNS)}
    xy = {k: v for k, v in xy.items() if k not in BANNED}
    arcs = []
    for a, (x1, y1) in xy.items():
        for b, (x2, y2) in xy.items():
            if a != b and abs(x1 - x2) <= 1 and abs(y1 - y2) <= 1:
                arcs.append((a, b, int(100 * hypot(x1 - x2, y1 - y2))))
    node = {v: k for k, v in xy.items()}
    crossings = []  # both diagonals of a grid cell, in all four directions
    for (x, y), a in node.items():
        corners = [a, node.get((x + 1, y + 1)), node.get((x + 1, y)), node.get((x, y + 1))]
        if None not in corners:
            p, q, r, s = corners
            crossings += [(*one, *other) for one in ((p, q), (q, p)) for other in ((r, s), (s, r))]

    m = gp.Container()
    n = gp.Set(m, "n", records=list(xy))
    i, j, k, h = (gp.Alias(m, name, n) for name in "ijkh")
    c = gp.Set(m, "c", records=list(wires), description="wires")
    c2 = gp.Alias(m, "c2", c)
    arc = gp.Set(m, "arc", domain=[n, n], records=[a[:2] for a in arcs])
    cross = gp.Set(m, "cross", domain=[n, n, n, n], records=crossings)
    first = gp.Set(m, "first", domain=[c, n], records=[(w, v[0]) for w, v in wires.items()])
    last = gp.Set(m, "last", domain=[c, n], records=[(w, v[1]) for w, v in wires.items()])
    dist = gp.Parameter(m, "dist", domain=[n, n], records=arcs)
    cuts = SubtourCuts(m, n, [])
    s, member = cuts.s, cuts.member

    x = gp.Variable(m, "x", type="binary", domain=[n, n, c], description="wire uses the arc")
    on_wire = gp.Variable(m, "on_wire", type="binary", domain=[n, c], description="node is on the wire")
    leave = gp.Equation(m, "leave", domain=[n, c])
    leave[n, c] = gp.Sum(arc[n, j], x[n, j, c]) == on_wire[n, c] - gp.Number(1).where[last[c, n]]
    enter = gp.Equation(m, "enter", domain=[n, c])
    enter[n, c] = gp.Sum(arc[i, n], x[i, n, c]) == on_wire[n, c] - gp.Number(1).where[first[c, n]]
    on_wire.fx[n, c].where[first[c, n] | last[c, n]] = 1
    disjoint = gp.Equation(m, "disjoint", domain=n)
    disjoint[n] = gp.Sum(c, on_wire[n, c]) <= 1
    subtour = gp.Equation(m, "subtour", domain=[s, n, c])
    subtour[s, k, c].where[member[s, k]] = (
        gp.Sum(arc[i, j].where[member[s, i] & member[s, j]], x[i, j, c])
        <= gp.Sum(member[s, i], on_wire[i, c]) - on_wire[k, c]
    )
    equations = [leave, enter, disjoint, subtour]
    if no_crossing:
        no_cross = gp.Equation(m, "no_cross", domain=[n, n, n, n, c, c])
        no_cross[cross[i, j, k, h], c, c2].where[~c.sameAs(c2)] = x[i, j, c] + x[k, h, c2] <= 1
        equations.append(no_cross)

    model = gp.Model(
        m,
        "wiring",
        equations=equations,
        problem="MIP",
        sense="min",
        objective=gp.Sum([arc[i, j], c], dist[i, j] * x[i, j, c]),
    )
    solve_with_cuts(model, cuts, lambda: [t for w in wires for t in cycles([a[:2] for a in used_arcs(x) if a[2] == w])])
    return round(model.objective_value), {w: [a[:2] for a in used_arcs(x) if a[2] == w] for w in wires}


def solve():
    length, wires = solve_wiring(WIRES)
    longer, longer_wires = solve_wiring(LONGER_WIRES)
    no_crossing, no_crossing_wires = solve_wiring(LONGER_WIRES, no_crossing=True)
    return {
        "objective": length,
        "objective_longer": longer,
        "objective_no_crossing": no_crossing,
        "wires": wires,
        "wires_longer": longer_wires,
        "wires_no_crossing": no_crossing_wires,
    }


if __name__ == "__main__":
    print(solve())
