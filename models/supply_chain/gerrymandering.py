"""Dividing a 5 x 10 grid into five connected regions so that the minority wins three of them
(Final_Gerrymandering_CP.ipynb).

The first two columns vote for the minority. Every region has ten cells, its cells are connected by a flow from a source
cell, and cells with a squared distance above 24 are not in the same region. The implications for the winner become
linear inequalities, using that a region has either at least six or at most four minority cells.
"""

import gamspy as gp

COLUMNS, ROWS, REGIONS, SIZE, WINS, MAX_SQUARED_DISTANCE = 5, 10, 5, 10, 3, 24


def solve():
    cells = {f"{c}_{r}": (c, r) for r in range(ROWS) for c in range(COLUMNS)}
    squared = {(a, b): (p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2 for a, p in cells.items() for b, q in cells.items()}
    m = gp.Container()
    n = gp.Set(m, "n", records=list(cells), description="cells")
    j = gp.Alias(m, "j", n)
    r = gp.Set(m, "r", records=[f"region{k}" for k in range(REGIONS)])
    minority = gp.Set(m, "minority", domain=n, records=[a for a, (c, _) in cells.items() if c <= 1])
    next_to = gp.Set(m, "next_to", domain=[n, n], records=[p for p, v in squared.items() if v == 1])
    far = gp.Set(
        m, "far", domain=[n, n], records=[p for p, v in squared.items() if v > MAX_SQUARED_DISTANCE and p[0] < p[1]]
    )

    assign = gp.Variable(m, "assign", type="binary", domain=[n, r])
    source = gp.Variable(m, "source", type="binary", domain=[n, r], description="the flow of the region starts here")
    win = gp.Variable(m, "win", type="binary", domain=r, description="the minority wins the region")
    flow = gp.Variable(m, "flow", type="positive", domain=[n, n, r])

    one_source = gp.Equation(m, "one_source", domain=r)
    one_source[r] = gp.Sum(n, source[n, r]) == 1
    size = gp.Equation(m, "size", domain=r)
    size[r] = gp.Sum(n, assign[n, r]) == SIZE
    one_region = gp.Equation(m, "one_region", domain=n)
    one_region[n] = gp.Sum(r, assign[n, r]) == 1
    won = gp.Equation(m, "won", domain=r)
    won[r] = gp.Sum(minority[n], assign[n, r]) >= (SIZE // 2 + 1) * win[r]
    lost = gp.Equation(m, "lost", domain=r)
    lost[r] = gp.Sum(minority[n], assign[n, r]) <= SIZE // 2 - 1 + (SIZE // 2 + 1) * win[r]
    wins = gp.Equation(m, "wins")
    wins[...] = gp.Sum(r, win[r]) == WINS
    balance = gp.Equation(m, "balance", domain=[n, r])
    balance[n, r] = SIZE * source[n, r] - assign[n, r] == gp.Sum(next_to[n, j], flow[n, j, r] - flow[j, n, r])
    inside = gp.Equation(m, "inside", domain=[n, r])
    inside[n, r] = source[n, r] <= assign[n, r]
    flow_from = gp.Equation(m, "flow_from", domain=[n, n, r])
    flow_from[next_to[n, j], r] = flow[n, j, r] <= SIZE * assign[n, r]
    flow_to = gp.Equation(m, "flow_to", domain=[n, n, r])
    flow_to[next_to[n, j], r] = flow[n, j, r] <= SIZE * assign[j, r]
    compact = gp.Equation(m, "compact", domain=[n, n, r])
    compact[far[n, j], r] = assign[n, r] + assign[j, r] <= 1

    model = gp.Model(m, "districts", equations=m.getEquations(), problem="MIP", sense=gp.Sense.FEASIBILITY)
    model.solve(options=gp.Options(threads=4, time_limit=600))
    feasible = model.status in (gp.ModelStatus.OptimalGlobal, gp.ModelStatus.Integer)
    assert feasible, model.status

    regions = {}
    for (cell, region), v in assign.toDict().items():
        if v > 0.5:
            regions.setdefault(region, []).append(cell)
    for members in regions.values():  # check that the region is connected
        reached = {members[0]}
        while new := {b for a in reached for b in members if squared[a, b] == 1} - reached:
            reached |= new
        assert reached == set(members)
    minority_cells = [sum(cells[a][0] <= 1 for a in members) for members in regions.values()]
    return {
        "feasible": feasible,
        "regions_won": sum(2 * k > SIZE for k in minority_cells),
        "region_sizes": sorted(len(members) for members in regions.values()),
        "regions": regions,
    }


if __name__ == "__main__":
    print(solve())
