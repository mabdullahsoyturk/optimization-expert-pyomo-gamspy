"""Shortest path and longest path through a random maze (maze.ipynb).

The shortest path is a min-cost flow. The longest path starts at the exit and may end anywhere; upstream models it
with a circuit constraint, here undirected links and cuts against separate loops replace it. A cell with two
neighbours is used only together with both, even at the end of the path, as upstream demands. The maze and the costs,
random upstream, are stored in data/maze.json.
"""

import json
from pathlib import Path

import gamspy as gp

DATA = Path(__file__).resolve().parents[2] / "data" / "maze.json"


def components(levels, cells):
    """Sets of cells that are connected by links of level one."""
    near = {c: [] for c in cells}
    for (a, b), level in levels.items():
        if level > 0.5:
            near[a].append(b)
            near[b].append(a)
    found, seen = [], set()
    for start in cells:
        if near[start] and start not in seen:
            stack, part = [start], set()
            while stack:
                cell = stack.pop()
                if cell not in part:
                    part.add(cell)
                    stack += near[cell]
            seen |= part
            found.append(part)
    return found


def solve():
    data = json.loads(DATA.read_text())
    entry, exit_ = "0", str(data["cells"] - 1)
    m = gp.Container()
    n = gp.Set(m, "n", records=range(data["cells"]), description="free cells")
    j, n2 = gp.Alias(m, "j", n), gp.Alias(m, "n2", n)
    k = gp.Set(m, "k", records=[f"k{a}" for a in range(1000)], description="loops")
    cost = gp.Parameter(m, "cost", domain=[n, j], records=data["cost"])
    arc = gp.Set(m, "arc", domain=[n, j])
    arc[n, j] = cost[n, j] > 0
    loop = gp.Set(m, "cycle", domain=[k, n], description="cells of loop k")

    flow = gp.Variable(m, "flow", "positive", [n, j])
    flow.up[n, j] = 1
    balance = gp.Equation(m, "balance", domain=n)
    balance[n] = (
        gp.Sum(arc[n, j], flow[n, j] - flow[j, n])
        == gp.Number(1).where[n.sameAs(entry)] - gp.Number(1).where[n.sameAs(exit_)]
    )
    shortest = gp.Model(
        m,
        "shortest",
        equations=[balance],
        problem="LP",
        sense=gp.Sense.MIN,
        objective=gp.Sum(arc, cost[arc] * flow[arc]),
    )
    shortest.solve()
    assert shortest.status == gp.ModelStatus.OptimalGlobal

    link = gp.Set(m, "link", domain=[n, j], description="neighbours, each pair once")
    link[arc[n, j]] = n.val < j.val
    on = gp.Variable(m, "on", "binary", [n, j], description="the path links two neighbours")
    use = gp.Variable(m, "use", "binary", n)
    end = gp.Variable(m, "end", "binary", n)
    end.fx[n].where[n.sameAs(exit_) | arc[n, exit_]] = 0
    neighbours = gp.Sum(arc[n, j], 1)
    degree = gp.Equation(m, "degree", domain=n)
    degree[n] = (
        gp.Sum(link[n, j], on[n, j]) + gp.Sum(link[j, n], on[j, n])
        == 2 * use[n] - end[n] - gp.Number(1).where[n.sameAs(exit_)]
    )
    start = gp.Equation(m, "start")
    start[...] = use[exit_] == 1
    one_end = gp.Equation(m, "one_end")
    one_end[...] = gp.Sum(n, end[n]) == 1
    both_used = gp.Equation(m, "both_used", domain=[n, j])
    both_used[link[n, j]] = 2 * on[n, j] <= use[n] + use[j]
    dead_end = gp.Equation(m, "dead_end", domain=n, description="a dead end at the entry can only be the end")
    dead_end[n].where[n.sameAs(entry) & (neighbours == 1)] = use[n] == end[n]
    corridor = gp.Equation(m, "corridor", domain=n)
    corridor[n].where[neighbours == 2] = 2 * use[n] <= gp.Sum(arc[n, j], use[j])
    connected = gp.Equation(m, "connected", domain=[k, n], description="the path crosses the border of a used loop")
    connected[k, n].where[loop[k, n]] = gp.Sum(link[n2, j].where[loop[k, n2] ^ loop[k, j]], on[n2, j]) >= 2 * use[
        n
    ] - gp.Sum(loop[k, n2], end[n2])
    longest = gp.Model(
        m,
        "longest",
        equations=[degree, start, one_end, both_used, dead_end, corridor, connected],
        problem="MIP",
        sense=gp.Sense.MAX,
        objective=gp.Sum(n, use[n]),
    )
    cuts = []
    while True:
        longest.solve(options=gp.Options(relative_optimality_gap=0, threads=4))
        assert longest.status == gp.ModelStatus.OptimalGlobal
        loops = [part for part in components(on.toDict(), n.toList()) if exit_ not in part]
        if not loops:
            return {"shortest": shortest.objective_value, "longest": longest.objective_value}
        cuts += loops
        loop.setRecords([(f"k{a}", cell) for a, part in enumerate(cuts) for cell in part])


if __name__ == "__main__":
    print(solve())
