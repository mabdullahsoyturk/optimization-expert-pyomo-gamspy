"""Cells from which a path can visit the whole board but one blocked cell (snake_chess_board.ipynb).

Upstream checks the cells one by one with a circuit constraint and skips cells that were the end of an earlier path.
Here every cell is checked, with undirected links and subtour cuts; the cuts stay valid for all starts.
"""

import gamspy as gp

BLOCKED = 35


def components(links, cells):
    near = {c: [] for c in cells}
    for a, b in links:
        near[a].append(b)
        near[b].append(a)
    found, seen = [], set()
    for start in cells:
        if start not in seen:
            stack, component = [start], []
            while stack:
                cell = stack.pop()
                if cell not in seen:
                    seen.add(cell)
                    component.append(cell)
                    stack += near[cell]
            found.append(component)
    return found


def solve():
    place = {8 * r + c: (r, c) for r in range(8) for c in range(8) if 8 * r + c != BLOCKED}
    m = gp.Container()
    i = gp.Set(m, "i", records=list(place), description="cells, numbered by row")
    j, i2 = gp.Alias(m, "j", i), gp.Alias(m, "i2", i)
    k = gp.Set(m, "k", records=[f"k{n}" for n in range(3000)], description="subtours")
    link = gp.Set(
        m,
        "link",
        domain=[i, j],
        records=[
            (p, q)
            for p, a in place.items()
            for q, b in place.items()
            if p < q and abs(a[0] - b[0]) + abs(a[1] - b[1]) == 1
        ],
    )
    inside = gp.Set(m, "inside", domain=[k, i])
    start = gp.Parameter(m, "start", domain=i, description="1 for the first cell")

    on = gp.Variable(m, "on", "binary", [i, j], description="the path uses the link")
    end = gp.Variable(m, "end", "binary", i)
    end.up[i] = 1 - start[i]
    degree = gp.Equation(m, "degree", domain=i)
    degree[i] = gp.Sum(link[i, j], on[i, j]) + gp.Sum(link[j, i], on[j, i]) == 2 - start[i] - end[i]
    one_end = gp.Equation(m, "one_end")
    one_end[...] = gp.Sum(i, end[i]) == 1
    subtour = gp.Equation(m, "subtour", domain=k)
    subtour[k].where[gp.Sum(inside[k, i], 1) > 0] = (
        gp.Sum(link[i2, j].where[inside[k, i2] ^ inside[k, j]], on[i2, j]) >= 1
    )
    path = gp.Model(m, "path", equations=m.getEquations(), problem="MIP", sense=gp.Sense.FEASIBILITY)

    feasible, cuts = [], []
    for cell in place:
        start.setRecords([(cell, 1)])
        end.up[i] = 1 - start[i]
        while True:
            path.solve(options=gp.Options(threads=2))
            if path.status in (gp.ModelStatus.IntegerInfeasible, gp.ModelStatus.InfeasibleGlobal):
                break
            assert path.status == gp.ModelStatus.OptimalGlobal
            parts = components([pair for pair, level in on.toDict().items() if level > 0.5], [str(c) for c in place])
            if len(parts) == 1:
                feasible.append(cell)
                break
            cuts += parts
            inside.setRecords([(f"k{n}", c) for n, part in enumerate(cuts) for c in part])
    return {"starts": feasible}


if __name__ == "__main__":
    print(solve())
