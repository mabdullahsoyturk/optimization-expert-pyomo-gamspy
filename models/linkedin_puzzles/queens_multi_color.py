"""Make a Queens board of connected regions (Queen_Linkedin_of_multi_color_chess_board_CP.ipynb).

There are eight regions with one queen each. The queens stand on the cells that feed the flow of their region; no two
share a row, a column or an edge. Region sizes differ by at most 20 cells. Any board will do, so the result is checked
instead of compared.
"""

import gamspy as gp


def connected(cells):
    seen, stack = set(), [min(cells)]
    while stack:
        a, b = stack.pop()
        if (a, b) in cells and (a, b) not in seen:
            seen.add((a, b))
            stack += [(a + 1, b), (a - 1, b), (a, b + 1), (a, b - 1)]
    return seen == cells


def solve(size=10, colours=8):
    m = gp.Container()
    r = gp.Set(m, "r", records=range(1, size + 1), description="rows and columns")
    c, r2, c2 = gp.Alias(m, "c", r), gp.Alias(m, "r2", r), gp.Alias(m, "c2", r)
    k = gp.Set(m, "k", records=[f"k{a}" for a in range(colours)], description="regions")
    k2 = gp.Alias(m, "k2", k)
    near = gp.Set(m, "near", domain=[r, c, r2, c2])
    near[r, c, r2, c2] = gp.math.abs(r.val - r2.val) + gp.math.abs(c.val - c2.val) == 1
    most = (size**2 + (colours - 1) * (size**2 // 5)) // colours  # largest region allowed by the size limit

    x = gp.Variable(m, "x", "binary", [r, c, k], description="cell belongs to region k")
    queen = gp.Variable(m, "queen", "binary", [r, c, k])
    source = gp.Variable(m, "source", "positive", [r, c, k])
    flow = gp.Variable(m, "flow", "positive", [r, c, r2, c2, k])

    one_region = gp.Equation(m, "one_region", domain=[r, c])
    one_region[r, c] = gp.Sum(k, x[r, c, k]) == 1
    one_queen = gp.Equation(m, "one_queen", domain=k)
    one_queen[k] = gp.Sum((r, c), queen[r, c, k]) == 1
    queen_inside = gp.Equation(m, "queen_inside", domain=[r, c, k])
    queen_inside[r, c, k] = queen[r, c, k] <= x[r, c, k]
    at_queen = gp.Equation(m, "at_queen", domain=[r, c, k])
    at_queen[r, c, k] = source[r, c, k] <= most * queen[r, c, k]
    balance = gp.Equation(m, "balance", domain=[r, c, k])
    balance[r, c, k] = source[r, c, k] - x[r, c, k] == gp.Sum(
        near[r, c, r2, c2], flow[r, c, r2, c2, k] - flow[r2, c2, r, c, k]
    )
    leave = gp.Equation(m, "leave", domain=[r, c, r2, c2, k])
    leave[near[r, c, r2, c2], k] = flow[r, c, r2, c2, k] <= most * x[r, c, k]
    enter = gp.Equation(m, "enter", domain=[r, c, r2, c2, k])
    enter[near[r, c, r2, c2], k] = flow[r, c, r2, c2, k] <= most * x[r2, c2, k]
    at_least_two = gp.Equation(m, "at_least_two", domain=k)
    at_least_two[k] = gp.Sum((r, c), x[r, c, k]) >= 2
    balanced = gp.Equation(m, "balanced", domain=[k, k2])
    balanced[k, k2].where[~k.sameAs(k2)] = gp.Sum((r, c), x[r, c, k] - x[r, c, k2]) <= size**2 // 5
    rows = gp.Equation(m, "rows", domain=r)
    rows[r] = gp.Sum((c, k), queen[r, c, k]) <= 1
    columns = gp.Equation(m, "columns", domain=c)
    columns[c] = gp.Sum((r, k), queen[r, c, k]) <= 1
    apart = gp.Equation(m, "apart", domain=[r, c])
    apart[r, c] = gp.Sum(k, queen[r, c, k]) + gp.Sum((near[r, c, r2, c2], k), queen[r2, c2, k]) <= 1

    in_order = gp.Equation(m, "in_order", domain=k, description="number the regions by the row of their queen")
    in_order[k].where[~k.first] = gp.Sum((r, c), r.val * (queen[r, c, k] - queen[r, c, k.lag(1)])) >= 1
    board = gp.Model(m, "board", equations=m.getEquations(), problem="MIP", sense=gp.Sense.FEASIBILITY)
    board.solve(options=gp.Options(threads=4))
    assert board.status in (gp.ModelStatus.OptimalGlobal, gp.ModelStatus.Integer)
    regions = {label: set() for label in k.toList()}
    for (a, b, label), level in x.toDict().items():
        if level > 0.5:
            regions[label].add((int(a), int(b)))
    queens = [(int(a), int(b)) for (a, b, _), level in queen.toDict().items() if level > 0.5]
    sizes = [len(cells) for cells in regions.values()]
    return {
        "feasible": sum(sizes) == size**2 and max(sizes) - min(sizes) <= size**2 // 5,
        "connected_regions": sum(connected(cells) for cells in regions.values()),
        "queens": len({a for a, _ in queens} & set(range(1, size + 1))),
    }


if __name__ == "__main__":
    print(solve())
