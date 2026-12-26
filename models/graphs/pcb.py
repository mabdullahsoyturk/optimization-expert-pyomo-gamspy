"""Connecting 16 pairs of terminals on a circuit board without crossings (PCB.py).

Every cell of the 12 x 15 grid belongs to exactly one of the paths. AddCircuit is replaced by degree constraints on
undirected connections; cycles that are not part of a path are cut off in a loop.
"""

import gamspy as gp

WIDTH, HEIGHT = 12, 15
START_X = [6, 4, 2, 1, 11, 3, 6, 3, 7, 2, 1, 4, 3, 6, 1, 11]
START_Y = [10, 15, 7, 15, 13, 9, 14, 14, 1, 11, 1, 3, 2, 4, 5, 8]
END_X = [10, 11, 11, 11, 12, 7, 12, 6, 9, 3, 10, 6, 7, 8, 5, 12]
END_Y = [8, 12, 7, 6, 15, 11, 14, 11, 10, 15, 4, 1, 4, 5, 5, 13]
MAX_CUTS = 500


def solve():
    cells = [(x, y) for x in range(1, WIDTH + 1) for y in range(1, HEIGHT + 1)]
    name = {cell: f"{cell[0]}_{cell[1]}" for cell in cells}
    ends = [(f"net{k + 1}", name[x, y]) for k, (x, y) in enumerate(zip(START_X, START_Y))]
    ends += [(f"net{k + 1}", name[x, y]) for k, (x, y) in enumerate(zip(END_X, END_Y))]
    edges = [(name[x, y], name[c]) for x, y in cells for c in ((x + 1, y), (x, y + 1)) if c in name]
    m = gp.Container()
    n = gp.Set(m, "n", records=list(name.values()), description="cells")
    j = gp.Alias(m, "j", n)
    g = gp.Set(m, "g", records=[f"net{k + 1}" for k in range(len(START_X))], description="pairs of terminals")
    s = gp.Set(m, "s", records=[f"cut{k}" for k in range(MAX_CUTS)])
    edge = gp.Set(m, "edge", domain=[n, n], records=edges)
    end = gp.Set(m, "end", domain=[g, n], records=ends)
    member = gp.Set(m, "member", domain=[s, n], description="cells of a cycle that was found")
    select = gp.Variable(m, "select", type="binary", domain=[n, g], description="cell belongs to the net")
    select.fx[n, g].where[end[g, n]] = 1
    x = gp.Variable(m, "x", type="binary", domain=[n, n, g], description="cells are connected in the net")

    one = gp.Equation(m, "one", domain=n)
    one[n] = gp.Sum(g, select[n, g]) == 1
    degree = gp.Equation(m, "degree", domain=[n, g])
    degree[n, g] = (
        gp.Sum(edge[n, j], x[n, j, g]) + gp.Sum(edge[j, n], x[j, n, g])
        == 2 * select[n, g] - (gp.Number(1).where[end[g, n]])
    )
    first = gp.Equation(m, "first", domain=[n, n, g])
    first[edge[n, j], g] = x[n, j, g] <= select[n, g]
    second = gp.Equation(m, "second", domain=[n, n, g])
    second[edge[n, j], g] = x[n, j, g] <= select[j, g]
    no_cycle = gp.Equation(m, "no_cycle", domain=s)
    no_cycle[s].where[gp.Sum(member[s, n], 1)] = (
        gp.Sum([edge[n, j], g], x[n, j, g].where[member[s, n] & member[s, j]]) <= gp.Sum(member[s, n], 1) - 1
    )
    model = gp.Model(m, "board", equations=m.getEquations(), problem="MIP", sense=gp.Sense.FEASIBILITY)

    # the smallest cycles are the 2 x 2 blocks
    cycles = [
        [name[a, b], name[a + 1, b], name[a, b + 1], name[a + 1, b + 1]] for a in range(1, 12) for b in range(1, 15)
    ]
    terminals = {}
    for net, cell in ends:
        terminals.setdefault(net, []).append(cell)
    while True:
        member.setRecords([(f"cut{k}", cell) for k, cycle in enumerate(cycles) for cell in cycle])
        model.solve(options=gp.Options(threads=4, time_limit=600))
        feasible = model.status in (gp.ModelStatus.OptimalGlobal, gp.ModelStatus.Integer)
        assert feasible, model.status
        neighbours = {}
        for (a, b, _), v in x.toDict().items():
            if v > 0.5:
                neighbours.setdefault(a, []).append(b)
                neighbours.setdefault(b, []).append(a)
        paths, visited = {}, set()
        for net, (first_cell, last_cell) in terminals.items():
            path = [first_cell]
            while path[-1] != last_cell:
                path.append(next(b for b in neighbours[path[-1]] if b not in path))
            paths[net] = path
            visited |= set(path)
        rest = set(name.values()) - visited
        if not rest:
            break
        while rest:
            cycle = [rest.pop()]
            while step := [b for b in neighbours[cycle[-1]] if b in rest]:
                cycle.append(step[0])
                rest.remove(step[0])
            cycles.append(cycle)
    return {"feasible": feasible, "cells": sum(map(len, paths.values())), "paths": paths}


if __name__ == "__main__":
    print(solve())
