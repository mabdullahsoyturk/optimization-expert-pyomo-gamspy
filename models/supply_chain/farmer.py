"""Dividing a field into rectangles of given areas (Farmer_CP_V1.ipynb).

Each rectangle contains exactly one source, whose number is the area. All possible rectangles are enumerated as in the
notebook. Because the areas sum up to the size of the field, the assignment of single cells in the notebook reduces to
covering every cell exactly once.
"""

import gamspy as gp

SIZE = 20
SOURCES = [  # area, x, y
    (12, 18, 5), (5, 13, 11), (15, 10, 2), (12, 3, 12), (8, 2, 7), (8, 8, 12), (6, 8, 0), (8, 8, 4),
    (4, 6, 14), (6, 11, 8), (10, 14, 0), (21, 15, 17), (15, 15, 8), (9, 16, 11), (21, 13, 18), (5, 3, 16),
    (12, 3, 1), (8, 10, 19), (4, 8, 9), (9, 2, 10), (4, 16, 3), (10, 2, 18), (6, 6, 12), (10, 3, 2),
    (10, 9, 17), (4, 2, 9), (5, 1, 17), (5, 12, 7), (12, 18, 2), (8, 6, 16), (12, 6, 8), (4, 8, 6),
    (10, 4, 2), (8, 1, 5), (9, 1, 14), (9, 12, 9), (15, 13, 2), (10, 7, 2), (15, 8, 16), (10, 5, 10),
    (6, 0, 0), (20, 19, 17),
]  # fmt: skip


def rectangles():
    """(source, x, y, width, height) of all rectangles with the area of the source and no other source inside."""
    found = []
    for k, (area, sx, sy) in enumerate(SOURCES):
        for width in range(1, area + 1):
            if area % width:
                continue
            height = area // width
            for x in range(max(0, sx - width + 1), min(sx, SIZE - width) + 1):
                for y in range(max(0, sy - height + 1), min(sy, SIZE - height) + 1):
                    inside = [q for q, (_, a, b) in enumerate(SOURCES) if x <= a < x + width and y <= b < y + height]
                    if inside == [k]:
                        found.append((k, x, y, width, height))
    return found


def solve():
    assert sum(s[0] for s in SOURCES) == SIZE**2
    options = rectangles()
    cells = [
        (q, f"x{a}", f"y{b}")
        for q, (_, x, y, width, height) in enumerate(options)
        for a in range(x, x + width)
        for b in range(y, y + height)
    ]
    m = gp.Container()
    x = gp.Set(m, "x", records=[f"x{k}" for k in range(SIZE)])
    y = gp.Set(m, "y", records=[f"y{k}" for k in range(SIZE)])
    r = gp.Set(m, "r", records=range(len(options)), description="possible rectangles")
    s = gp.Set(m, "s", records=[f"s{k}" for k in range(len(SOURCES))], description="sources")
    of_source = gp.Set(m, "of_source", domain=[s, r], records=[(f"s{o[0]}", q) for q, o in enumerate(options)])
    covers = gp.Set(m, "covers", domain=[r, x, y], records=cells)
    select = gp.Variable(m, "select", type="binary", domain=r)

    one_each = gp.Equation(m, "one_each", domain=s)
    one_each[s] = gp.Sum(of_source[s, r], select[r]) == 1
    cover = gp.Equation(m, "cover", domain=[x, y])
    cover[x, y] = gp.Sum(covers[r, x, y], select[r]) == 1
    model = gp.Model(m, "field", equations=m.getEquations(), problem="MIP", sense=gp.Sense.FEASIBILITY)
    model.solve()
    feasible = model.status in (gp.ModelStatus.OptimalGlobal, gp.ModelStatus.Integer)
    assert feasible, model.status
    chosen = sorted(options[int(q)] for q, v in select.toDict().items() if v > 0.5)
    return {
        "feasible": feasible,
        "count": len(chosen),
        "area": sum(o[3] * o[4] for o in chosen),
        "rectangles": [list(o[1:]) for o in chosen],
    }


if __name__ == "__main__":
    print(solve())
