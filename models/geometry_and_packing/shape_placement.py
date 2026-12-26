"""Cover a board with eight shapes so that equal shapes do not touch (shape_placement.ipynb).

Every shape is used at least twice, the areas covered by two shapes differ by at most five cells, and the uncovered
area is minimized. Upstream forbids each pair of touching placements; here every 2 x 2 block meets at most one
placement of a shape, which says the same and is stronger. Upstream has no optimality proof for all shapes on 20 x
20 cells after three minutes; the default here is the first five shapes on 8 x 8 cells.
"""

import gamspy as gp

SHAPES = {
    1: [(0, 0), (0, -1), (0, -2), (0, -3)],
    2: [(0, 0), (1, 0), (1, 1), (0, 1)],
    3: [(0, 0), (1, 0), (1, 1), (1, -1)],
    4: [(0, 0), (0, 1), (1, 1), (2, 1)],
    5: [(0, 0), (0, 1), (1, 1), (1, 2)],
    6: [(0, 0), (1, 0), (2, 0), (3, 0), (1, -1), (2, 1)],
    7: [(0, 0), (1, 0), (2, 0), (3, 0), (1, -1), (1, 1)],
    8: [(0, 0), (1, 0), (2, 0), (0, 1), (1, -1), (1, 1)],
}


def solve(size=8, shapes=(1, 2, 3, 4, 5)):
    board = {(a, b) for a in range(size) for b in range(size)}
    places = {}
    for p in shapes:
        for a, b in sorted(board):
            cells = {(a + da, b + db) for da, db in SHAPES[p]}
            if cells <= board:
                places[f"p{p}_{a}_{b}"] = (p, cells)
    blocks = {
        f"b{a}_{b}": {(a, b), (a + 1, b), (a, b + 1), (a + 1, b + 1)} for a in range(size - 1) for b in range(size - 1)
    }

    m = gp.Container()
    p = gp.Set(m, "p", records=[f"p{k}" for k in shapes], description="shapes")
    q = gp.Alias(m, "q", p)
    k = gp.Set(m, "k", records=list(places), description="placements")
    c = gp.Set(m, "c", records=[f"c{a}_{b}" for a, b in sorted(board)], description="cells")
    b = gp.Set(m, "b", records=list(blocks), description="2 x 2 blocks")
    of = gp.Set(m, "of", domain=[p, k], records=[(f"p{s}", name) for name, (s, _) in places.items()])
    covers = gp.Set(
        m, "covers", domain=[k, c], records=[(name, f"c{a}_{b}") for name, (_, cs) in places.items() for a, b in cs]
    )
    meets = gp.Set(
        m,
        "meets",
        domain=[k, b],
        records=[(name, block) for name, (_, cs) in places.items() for block, four in blocks.items() if cs & four],
    )
    area = gp.Parameter(m, "area", domain=p, records=[(f"p{s}", len(SHAPES[s])) for s in shapes])

    use = gp.Variable(m, "use", "binary", k)
    bare = gp.Variable(m, "bare", "positive", c, description="cell is not covered")
    cover = gp.Equation(m, "cover", domain=c)
    cover[c] = gp.Sum(covers[k, c], use[k]) + bare[c] == 1
    twice = gp.Equation(m, "twice", domain=p)
    twice[p] = gp.Sum(of[p, k], use[k]) >= 2
    balanced = gp.Equation(m, "balanced", domain=[p, q])
    balanced[p, q].where[~p.sameAs(q)] = area[p] * gp.Sum(of[p, k], use[k]) - area[q] * gp.Sum(of[q, k], use[k]) <= 5
    apart = gp.Equation(m, "apart", domain=[p, b])
    apart[p, b] = gp.Sum(meets[k, b].where[of[p, k]], use[k]) <= 1
    placement = gp.Model(
        m, "placement", equations=m.getEquations(), problem="MIP", sense=gp.Sense.MIN, objective=gp.Sum(c, bare[c])
    )
    placement.solve(options=gp.Options(relative_optimality_gap=0, threads=4))
    assert placement.status == gp.ModelStatus.OptimalGlobal
    return {"objective": placement.objective_value}


if __name__ == "__main__":
    print(solve())
