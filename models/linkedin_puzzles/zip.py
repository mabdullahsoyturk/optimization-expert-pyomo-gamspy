"""LinkedIn Zip: visit all cells of a grid, eight of them in a given order (ZIP_LInkedin_CP.ipynb).

Upstream tries random seeds until a puzzle has a solution; the first one found (seed 648) is used here. Instead of a
circuit constraint with visit times, every cell gets one position on the path and consecutive cells are neighbours.
"""

import gamspy as gp

ORDER = [11, 20, 14, 7, 26, 28, 22, 10]


def solve(size=6):
    m = gp.Container()
    i = gp.Set(m, "i", records=range(size**2), description="cells, and positions on the path")
    j, t = gp.Alias(m, "j", i), gp.Alias(m, "t", i)
    near = gp.Set(
        m,
        "near",
        domain=[i, j],
        records=[
            (p, q)
            for p in range(size**2)
            for q in range(size**2)
            if abs(p // size - q // size) + abs(p % size - q % size) == 1
        ],
    )
    s = gp.Set(m, "s", records=[f"s{k}" for k in range(len(ORDER))], description="numbered cells")
    stop = gp.Set(m, "stop", domain=[s, i], records=[(f"s{k}", cell) for k, cell in enumerate(ORDER)])

    at = gp.Variable(m, "at", "binary", [i, t], description="cell i is visited in position t")
    at.fx[str(ORDER[0]), "0"] = 1
    at.fx[str(ORDER[-1]), str(size**2 - 1)] = 1
    one_position = gp.Equation(m, "one_position", domain=i)
    one_position[i] = gp.Sum(t, at[i, t]) == 1
    one_cell = gp.Equation(m, "one_cell", domain=t)
    one_cell[t] = gp.Sum(i, at[i, t]) == 1
    onward = gp.Equation(m, "onward", domain=[i, t])
    onward[i, t].where[~t.last] = at[i, t] <= gp.Sum(near[i, j], at[j, t.lead(1)])
    back = gp.Equation(m, "back", domain=[i, t])
    back[i, t].where[~t.first] = at[i, t] <= gp.Sum(near[i, j], at[j, t.lag(1)])
    in_order = gp.Equation(m, "in_order", domain=s)
    in_order[s].where[~s.last] = gp.Sum((stop[s, i], t), t.val * at[i, t]) + 1 <= gp.Sum(
        (stop[s.lead(1), i], t), t.val * at[i, t]
    )
    puzzle = gp.Model(m, "puzzle", equations=m.getEquations(), problem="MIP", sense=gp.Sense.FEASIBILITY)
    puzzle.solve(options=gp.Options(threads=4))
    assert puzzle.status == gp.ModelStatus.OptimalGlobal
    position = {int(k): int(cell) for (cell, k), level in at.toDict().items() if level > 0.5}
    path = [position[k] for k in range(size**2)]
    assert [cell for cell in path if cell in ORDER] == ORDER
    return {"objective": len(path) - 1, "path": path}


if __name__ == "__main__":
    print(solve())
