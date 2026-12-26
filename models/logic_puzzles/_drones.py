"""Slitherlink flown by drones: every clue is served by one drone, tours start at a depot.

Upstream asks for any feasible flight on puzzles of 20 x 30 and 30 x 45 cells and finds none within its time limit.
Here the objective that is commented out upstream (total number of moves) is switched on, and the 5 x 5 puzzle and
the depots that are commented out in the first script are used. The circuit constraints become degree equations and
a flow that reaches every visited dot from a depot of the tour.
"""

from pathlib import Path

import gamspy as gp

DATA = Path(__file__).resolve().parents[2] / "data" / "slitherlink_5x5.txt"
DEPOTS = [1, 13, 7]


def fly(drones, count_dots, max_moves):
    """Minimize the moves of `drones` drones.

    A clue v needs v arcs of its drone around the cell or, with `count_dots`, v visited corners of the cell.
    """
    puzzle = DATA.read_text().split()
    height, width = len(puzzle), len(puzzle[0])
    dots = {width * a + a + b + 1: (a, b) for a in range(height + 1) for b in range(width + 1)}
    number = {dot: str(key) for key, dot in dots.items()}
    clues = {(a, b): int(s) for a, row in enumerate(puzzle) for b, s in enumerate(row) if s != "."}
    corners = {cell: [(cell[0] + da, cell[1] + db) for da in (0, 1) for db in (0, 1)] for cell in clues}

    n = len(dots)
    m = gp.Container()
    i = gp.Set(m, "i", records=list(number.values()), description="dots")
    j = gp.Alias(m, "j", i)
    d = gp.Set(m, "d", records=[f"d{k}" for k in range(drones)], description="drones")
    c = gp.Set(m, "c", records=[f"c{a}_{b}" for a, b in clues], description="cells with a clue")
    near = gp.Set(
        m,
        "near",
        domain=[i, j],
        records=[
            (key, number[a + da, b + db])
            for (a, b), key in number.items()
            for da, db in ((0, 1), (1, 0), (0, -1), (-1, 0))
            if (a + da, b + db) in number
        ],
    )
    corner = gp.Set(
        m, "corner", domain=[c, i], records=[(f"c{a}_{b}", number[dot]) for (a, b), ds in corners.items() for dot in ds]
    )
    clue = gp.Parameter(m, "clue", domain=c, records=[(f"c{a}_{b}", v) for (a, b), v in clues.items()])
    depot = gp.Set(m, "depot", domain=i, records=DEPOTS)

    x = gp.Variable(m, "x", "binary", [i, j, d], description="drone d flies from i to j")
    visit = gp.Variable(m, "visit", "binary", [i, d])
    used = gp.Variable(m, "used", "binary", d)
    serve = gp.Variable(m, "serve", "binary", [c, d], description="clue c is served by drone d")

    leave = gp.Equation(m, "leave", domain=[i, d])
    leave[i, d] = gp.Sum(near[i, j], x[i, j, d]) == visit[i, d]
    enter = gp.Equation(m, "enter", domain=[i, d])
    enter[i, d] = gp.Sum(near[j, i], x[j, i, d]) == visit[i, d]
    arc_used = gp.Equation(m, "arc_used", domain=[i, j, d])
    arc_used[near[i, j], d] = x[i, j, d] <= used[d]
    dot_used = gp.Equation(m, "dot_used", domain=[i, d])
    dot_used[i, d] = visit[i, d] <= used[d]
    one_drone = gp.Equation(m, "one_drone", domain=c)
    one_drone[c] = gp.Sum(d, serve[c, d]) == 1
    serve_used = gp.Equation(m, "serve_used", domain=[c, d])
    serve_used[c, d] = serve[c, d] <= used[d]
    at_depot = gp.Equation(m, "at_depot", domain=d)
    at_depot[d] = gp.Sum(depot[i], visit[i, d]) >= used[d]
    count = gp.Equation(m, "count", domain=[c, d])
    if count_dots:
        count[c, d] = gp.Sum(corner[c, i], visit[i, d]) >= clue[c] * serve[c, d]
    else:
        count[c, d] = gp.Sum(near[i, j].where[corner[c, i] & corner[c, j]], x[i, j, d]) >= clue[c] * serve[c, d]
    range_limit = gp.Equation(m, "range_limit", domain=d)
    range_limit[d] = gp.Sum(near[i, j], x[i, j, d]) <= max_moves * used[d]
    root = gp.Variable(m, "root", "binary", [i, d], description="depot from which the tour is counted")
    flow = gp.Variable(m, "flow", "positive", [i, j, d], description="dots still to visit")
    one_root = gp.Equation(m, "one_root", domain=d)
    one_root[d] = gp.Sum(depot[i], root[i, d]) == used[d]
    root_visited = gp.Equation(m, "root_visited", domain=[i, d])
    root_visited[depot[i], d] = root[i, d] <= visit[i, d]
    flow_limit = gp.Equation(m, "flow_limit", domain=[i, j, d])
    flow_limit[near[i, j], d] = flow[i, j, d] <= n * x[i, j, d]
    balance = gp.Equation(m, "balance", domain=[i, d])
    balance[i, d] = (
        gp.Sum(near[j, i], flow[j, i, d]) - gp.Sum(near[i, j], flow[i, j, d])
        >= visit[i, d] - n * root[i, d].where[depot[i]]
    )
    in_order = gp.Equation(m, "in_order", domain=d, description="the drones are equal")
    in_order[d].where[~d.first] = used[d] <= used[d.lag(1)]

    flight = gp.Model(
        m,
        "flight",
        equations=m.getEquations(),
        problem="MIP",
        sense=gp.Sense.MIN,
        objective=gp.Sum((near[i, j], d), x[i, j, d]),
    )
    flight.solve(options=gp.Options(relative_optimality_gap=0, threads=4))
    assert flight.status == gp.ModelStatus.OptimalGlobal
    return {"objective": flight.objective_value, "moves": [key for key, level in x.toDict().items() if level > 0.5]}
