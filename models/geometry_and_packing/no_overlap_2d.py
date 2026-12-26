"""Place ten rectangles in a 20 x 10 box without overlap (2d_no_overlap.ipynb).

The sizes, random upstream, are the ones saved in the notebook. The no-overlap constraint becomes a choice of a side
for every pair. Any placement will do, so the result is checked instead of compared.
"""

import gamspy as gp

SIZES = [(7, 1), (5, 2), (2, 3), (3, 2), (3, 5), (7, 4), (6, 4), (2, 4), (1, 2), (2, 4)]


def solve(length=20, width=10):
    m = gp.Container()
    i = gp.Set(m, "i", records=range(1, len(SIZES) + 1), description="rectangles")
    j = gp.Alias(m, "j", i)
    d = gp.Set(m, "d", records=["x", "y"], description="directions")
    size = gp.Parameter(
        m,
        "size",
        domain=[i, d],
        records=[(k, axis, s[n]) for k, s in enumerate(SIZES, 1) for n, axis in enumerate("xy")],
    )
    box = gp.Parameter(m, "box", domain=d, records=[("x", length), ("y", width)])
    pos = gp.Variable(m, "pos", "integer", [i, d], description="lower corner")
    pos.up[i, d] = box[d] - size[i, d]
    before = gp.Variable(m, "before", "binary", [i, j, d], description="i ends before j starts in direction d")
    apart = gp.Equation(m, "apart", domain=[i, j, d])
    apart[i, j, d].where[~i.sameAs(j)] = pos[i, d] + size[i, d] <= pos[j, d] + box[d] * (1 - before[i, j, d])
    one_side = gp.Equation(m, "one_side", domain=[i, j])
    one_side[i, j].where[i.val < j.val] = gp.Sum(d, before[i, j, d] + before[j, i, d]) >= 1
    packing = gp.Model(m, "packing", equations=m.getEquations(), problem="MIP", sense=gp.Sense.FEASIBILITY)
    packing.solve()
    assert packing.status == gp.ModelStatus.OptimalGlobal
    level = pos.toDict()
    covered = {
        (a, b)
        for k, (dx, dy) in enumerate(SIZES, 1)
        for a in range(round(level[str(k), "x"]), round(level[str(k), "x"]) + dx)
        for b in range(round(level[str(k), "y"]), round(level[str(k), "y"]) + dy)
    }
    return {"feasible": True, "covered_area": len(covered)}


if __name__ == "__main__":
    print(solve())
