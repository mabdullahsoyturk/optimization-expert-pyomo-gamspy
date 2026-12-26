"""Model behind snake_egg.py and snake_egg_modular.py."""

import gamspy as gp


def place_eggs(start, end, size=6):
    """Return (number of arcs, cells of every group), or (None, None) if there is no solution.

    Cells are numbered from 1; group 0 is the snake, which runs from `end` to `start`.
    """
    place = {size * a + b + 1: (a, b) for a in range(size) for b in range(size)}
    m = gp.Container()
    i = gp.Set(m, "i", records=list(place), description="cells")
    j = gp.Alias(m, "j", i)
    g = gp.Set(m, "g", records=[f"g{k}" for k in range(size)], description="snake (g0) and eggs")
    n = gp.Set(m, "n", domain=g, records=[f"g{k}" for k in range(1, size)], description="eggs")
    eggs = gp.Parameter(m, "eggs", domain=g, records=[(f"g{k}", k) for k in range(1, size)], description="cells of egg")
    near = gp.Set(
        m,
        "near",
        domain=[i, j],
        records=[(p, q) for p, (a, b) in place.items() for q, (c, d) in place.items() if abs(a - c) + abs(b - d) == 1],
    )
    first = gp.Set(m, "first", domain=i, records=[end], description="first cell of the snake")
    last = gp.Set(m, "last", domain=i, records=[start], description="last cell of the snake")

    x = gp.Variable(m, "x", "binary", [i, g], description="cell i belongs to group g")
    arc = gp.Variable(m, "arc", "binary", [i, j], description="the snake moves from i to j")
    source = gp.Variable(m, "source", "binary", [i, g])
    flow = gp.Variable(m, "flow", "positive", [i, j, g])
    x.fx[first, "g0"] = 1
    x.fx[last, "g0"] = 1

    one_group = gp.Equation(m, "one_group", domain=i)
    one_group[i] = gp.Sum(g, x[i, g]) == 1
    leave = gp.Equation(m, "leave", domain=i)
    leave[i] = gp.Sum(near[i, j], arc[i, j]) == x[i, "g0"] - gp.Number(1).where[last[i]]
    enter = gp.Equation(m, "enter", domain=i)
    enter[i] = gp.Sum(near[j, i], arc[j, i]) == x[i, "g0"] - gp.Number(1).where[first[i]]
    snake_arc = gp.Equation(m, "snake_arc", domain=[i, j], description="flow follows the snake")
    snake_arc[near[i, j]] = flow[i, j, "g0"] <= size**2 * arc[i, j]
    snake_flow = gp.Equation(m, "snake_flow", domain=i, description="every snake cell uses one unit from the first")
    snake_flow[i].where[~first[i]] = gp.Sum(near[j, i], flow[j, i, "g0"] - flow[i, j, "g0"]) == x[i, "g0"]

    egg_size = gp.Equation(m, "egg_size", domain=g)
    egg_size[n] = gp.Sum(i, x[i, n]) == eggs[n]
    one_source = gp.Equation(m, "one_source", domain=g)
    one_source[n] = gp.Sum(i, source[i, n]) == 1
    source_inside = gp.Equation(m, "source_inside", domain=[i, g])
    source_inside[i, n] = source[i, n] <= x[i, n]
    egg_flow = gp.Equation(m, "egg_flow", domain=[i, g])
    egg_flow[i, n] = eggs[n] * source[i, n] - x[i, n] == gp.Sum(near[i, j], flow[i, j, n] - flow[j, i, n])
    egg_leave = gp.Equation(m, "egg_leave", domain=[i, j, g])
    egg_leave[near[i, j], n] = flow[i, j, n] <= (eggs[n] - 1) * x[i, n]
    egg_enter = gp.Equation(m, "egg_enter", domain=[i, j, g])
    egg_enter[near[i, j], n] = flow[i, j, n] <= (eggs[n] - 1) * x[j, n]

    egg = gp.Model(
        m, "egg", equations=m.getEquations(), problem="MIP", sense=gp.Sense.MIN, objective=gp.Sum(near, arc[near])
    )
    egg.solve(options=gp.Options(relative_optimality_gap=0, threads=4))
    if egg.status in (gp.ModelStatus.IntegerInfeasible, gp.ModelStatus.InfeasibleGlobal):
        return None, None
    assert egg.status == gp.ModelStatus.OptimalGlobal
    cells = {k: [] for k in g.toList()}
    for (cell, k), level in x.toDict().items():
        if level > 0.5:
            cells[k].append(int(cell))
    return egg.objective_value, cells
