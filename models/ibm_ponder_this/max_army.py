"""Most valuable army of chess pieces that do not attack each other (IBM_max_Army.ipynb).

As upstream, a piece reaches all cells on its lines even if another piece stands in between. Upstream stops after 30
seconds with 278 points and no proof. The pairwise conflicts are combined to groups (lines and 2 x 2 blocks) in which
every pair of cells is in conflict. The bound is still too weak for the 8 x 8 board, so the default here is 6 x 6.
"""

import gamspy as gp

VALUE = {"K": 14, "R": 28, "Q": 28, "N": 7, "B": 16}


def reaches(piece, dy, dx):
    dy, dx = abs(dy), abs(dx)
    rook, bishop = dy == 0 or dx == 0, dy == dx
    return {
        "K": max(dy, dx) == 1,
        "R": rook,
        "Q": rook or bishop,
        "N": {dy, dx} == {1, 2},
        "B": bishop,
    }[piece]


def solve(size=6):
    cells = {f"r{a}c{b}": (a, b) for a in range(size) for b in range(size)}
    groups = {}
    for d in range(size):
        groups[f"row{d}"] = ("RQ", [s for s, (a, _) in cells.items() if a == d])
        groups[f"col{d}"] = ("RQ", [s for s, (_, b) in cells.items() if b == d])
    for d in range(2 - size, size - 1):
        groups[f"down{d}"] = ("QB", [s for s, (a, b) in cells.items() if a - b == d])
        groups[f"up{d}"] = ("QB", [s for s, (a, b) in cells.items() if a + b == d + size - 1])
    for d in range((size - 1) ** 2):
        groups[f"block{d}"] = (
            "K",
            [s for s, (a, b) in cells.items() if a - d // (size - 1) in (0, 1) and b - d % (size - 1) in (0, 1)],
        )

    m = gp.Container()
    n = gp.Set(m, "n", records=list(cells), description="cells")
    k = gp.Alias(m, "k", n)
    p = gp.Set(m, "p", records=list(VALUE), description="pieces")
    value = gp.Parameter(m, "value", domain=p, records=list(VALUE.items()))
    attack = gp.Set(
        m,
        "attack",
        domain=[p, k, n],
        records=[
            (piece, s, t)
            for piece in VALUE
            for s, a in cells.items()
            for t, b in cells.items()
            if s != t and reaches(piece, a[0] - b[0], a[1] - b[1])
        ],
        description="piece p on k attacks n",
    )
    g = gp.Set(m, "g", records=list(groups), description="groups of cells that attack each other")
    inside = gp.Set(m, "inside", domain=[g, n], records=[(name, s) for name, (_, part) in groups.items() for s in part])
    covers = gp.Set(
        m,
        "covers",
        domain=[g, p],
        records=[(name, piece) for name, (pieces, _) in groups.items() for piece in pieces],
        description="pieces that attack the whole group",
    )
    x = gp.Variable(m, "x", "binary", [n, p])
    one_of_each = gp.Equation(m, "one_of_each", domain=p)
    one_of_each[p] = gp.Sum(n, x[n, p]) >= 1
    one_piece = gp.Equation(m, "one_piece", domain=n)
    one_piece[n] = gp.Sum(p, x[n, p]) <= 1
    leap = gp.Equation(m, "leap", domain=[k, n], description="a knight on k excludes any piece on n")
    leap[k, n].where[attack["N", k, n]] = x[k, "N"] + gp.Sum(p, x[n, p]) <= 1
    group = gp.Equation(m, "group", domain=[g, n], description="at most one attacker in a group, or another piece on n")
    group[inside[g, n]] = (
        gp.Sum(gp.Domain(k, p).where[inside[g, k] & covers[g, p]], x[k, p]) + gp.Sum(p.where[~covers[g, p]], x[n, p])
        <= 1
    )
    army = gp.Model(
        m,
        "army",
        equations=m.getEquations(),
        problem="MIP",
        sense=gp.Sense.MAX,
        objective=gp.Sum((n, p), value[p] * x[n, p]),
    )
    army.solve(options=gp.Options(relative_optimality_gap=0, threads=4, time_limit=80))
    assert army.status == gp.ModelStatus.OptimalGlobal, army.objective_estimation
    pieces = {piece: sum(level > 0.5 for (_, q), level in x.toDict().items() if q == piece) for piece in VALUE}
    return {"objective": army.objective_value, "pieces": pieces}


if __name__ == "__main__":
    print(solve())
