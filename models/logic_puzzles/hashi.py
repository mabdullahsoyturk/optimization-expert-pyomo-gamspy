"""Hashi: connect islands by one or two bridges per line without crossings (HAshi puzzle-git.ipynb).

The objective is the number of island pairs that are joined, as upstream.
"""

import csv
from pathlib import Path

import gamspy as gp

DATA = Path(__file__).resolve().parents[2] / "data" / "Hashi2.csv"


def read_islands():
    rows = list(csv.reader(DATA.open()))[1:]
    cells = [(x, y, int(rows[y][x] or 0)) for x in range(len(rows[0])) for y in range(len(rows))]
    return {str(k): cell for k, cell in enumerate((c for c in cells if c[2] > 0), start=1)}


def conflict(a, b):
    """True if two axis-parallel segments between islands cross or overlap."""
    (ax1, ax2), (ay1, ay2) = (sorted(p[k] for p in a) for k in (0, 1))
    (bx1, bx2), (by1, by2) = (sorted(p[k] for p in b) for k in (0, 1))
    dx, dy = min(ax2, bx2) - max(ax1, bx1), min(ay2, by2) - max(ay1, by1)
    if dx < 0 or dy < 0:
        return False
    return dx + dy > 0 or not {*a} & {*b}


def solve():
    islands = read_islands()
    ends = {
        (a, b): (islands[a][:2], islands[b][:2])
        for a in islands
        for b in islands
        if int(a) > int(b) and (islands[a][0] == islands[b][0] or islands[a][1] == islands[b][1])
    }
    crossing = [(*e, *f) for e in ends for f in ends if e < f and conflict(ends[e], ends[f])]

    m = gp.Container()
    i = gp.Set(m, "i", records=list(islands), description="islands")
    j, i2, j2 = (gp.Alias(m, name, i) for name in ("j", "i2", "j2"))
    line = gp.Set(m, "line", domain=[i, j], records=list(ends), description="island pairs in one row or column")
    cross = gp.Set(m, "cross", domain=[i, j, i2, j2], records=crossing, description="pairs that exclude each other")
    degree = gp.Parameter(m, "degree", domain=i, records=[(key, v[2]) for key, v in islands.items()])
    root = gp.Set(m, "root", domain=i, records=["1"])

    bridges = gp.Variable(m, "bridges", "integer", [i, j], description="number of bridges")
    used = gp.Variable(m, "used", "binary", [i, j])
    flow = gp.Variable(m, "flow", "positive", [i, j], description="flow that proves connectivity")
    supply = gp.Variable(m, "supply", "positive")
    bridges.up[i, j] = 2
    flow.up[i, j] = 1
    supply.up[...] = 1

    sums = gp.Equation(m, "sums", domain=i)
    sums[i] = degree[i] == gp.Sum(line[i, j], bridges[i, j]) + gp.Sum(line[j, i], bridges[j, i])
    no_crossing = gp.Equation(m, "no_crossing", domain=[i, j, i2, j2])
    no_crossing[cross[i, j, i2, j2]] = used[i, j] + used[i2, j2] <= 1
    at_most = gp.Equation(m, "at_most", domain=[i, j])
    at_most[line[i, j]] = bridges[i, j] <= 2 * used[i, j]
    at_least = gp.Equation(m, "at_least", domain=[i, j])
    at_least[line[i, j]] = bridges[i, j] >= used[i, j]
    balance = gp.Equation(m, "balance", domain=i)
    balance[i] = supply.where[root[i]] - 0.001 == gp.Sum(j.where[line[i, j] | line[j, i]], flow[i, j] - flow[j, i])
    forward = gp.Equation(m, "forward", domain=[i, j])
    forward[line[i, j]] = flow[i, j] <= used[i, j]
    backward = gp.Equation(m, "backward", domain=[i, j])
    backward[line[i, j]] = flow[j, i] <= used[i, j]

    hashi = gp.Model(
        m, "hashi", equations=m.getEquations(), problem="MIP", sense=gp.Sense.MIN, objective=gp.Sum(line, used[line])
    )
    hashi.solve(options=gp.Options(relative_optimality_gap=0))
    assert hashi.status == gp.ModelStatus.OptimalGlobal
    built = {f"{a}-{b}": round(v) for (a, b), v in bridges.toDict().items() if v > 0.5}
    return {"objective": hashi.objective_value, "bridges": built}


if __name__ == "__main__":
    print(solve())
