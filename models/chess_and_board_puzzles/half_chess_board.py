"""Split a chess board into two connected halves, the black one mostly in the upper part (half_chess_board.ipynb).

Upstream finds one split and then seven more, each time excluding the ones found before.
"""

import gamspy as gp


def connected(cells):
    seen, stack = set(), [next(iter(cells))]
    while stack:
        a, b = stack.pop()
        if (a, b) in cells and (a, b) not in seen:
            seen.add((a, b))
            stack += [(a + 1, b), (a - 1, b), (a, b + 1), (a, b - 1)]
    return seen == set(cells)


def solve(splits=8):
    m = gp.Container()
    y = gp.Set(m, "y", records=range(1, 9), description="rows from the top, and columns")
    x, y2, x2 = gp.Alias(m, "x", y), gp.Alias(m, "y2", y), gp.Alias(m, "x2", y)
    h = gp.Set(m, "h", records=["black", "white"], description="halves")
    s = gp.Set(m, "s", records=[f"s{k}" for k in range(splits)], description="splits found")
    near = gp.Set(m, "near", domain=[y, x, y2, x2])
    near[y, x, y2, x2] = gp.math.abs(y.val - y2.val) + gp.math.abs(x.val - x2.val) == 1
    old = gp.Parameter(m, "old", domain=[s, y, x], description="1 if black in split s")

    half = gp.Variable(m, "half", "binary", [h, y, x], description="cell belongs to half h")
    source = gp.Variable(m, "source", "binary", [h, y, x], description="cell that feeds the flow of half h")
    flow = gp.Variable(m, "flow", "positive", [h, y, x, y2, x2])

    one_half = gp.Equation(m, "one_half", domain=[y, x])
    one_half[y, x] = gp.Sum(h, half[h, y, x]) == 1
    one_source = gp.Equation(m, "one_source", domain=h)
    one_source[h] = gp.Sum((y, x), source[h, y, x]) == 1
    source_inside = gp.Equation(m, "source_inside", domain=[h, y, x])
    source_inside[h, y, x] = source[h, y, x] <= half[h, y, x]
    balance = gp.Equation(m, "balance", domain=[h, y, x])
    balance[h, y, x] = 32 * source[h, y, x] - half[h, y, x] == gp.Sum(
        near[y, x, y2, x2], flow[h, y, x, y2, x2] - flow[h, y2, x2, y, x]
    )
    leave = gp.Equation(m, "leave", domain=[h, y, x, y2, x2])
    leave[h, near[y, x, y2, x2]] = flow[h, y, x, y2, x2] <= 32 * half[h, y, x]
    enter = gp.Equation(m, "enter", domain=[h, y, x, y2, x2])
    enter[h, near[y, x, y2, x2]] = flow[h, y, x, y2, x2] <= 32 * half[h, y2, x2]
    upper = gp.Equation(m, "upper")
    upper[...] = gp.Sum((y, x), half["black", y, x] * gp.math.sign(4.5 - y.val)) >= 0
    equal = gp.Equation(m, "equal")
    equal[...] = gp.Sum((y, x), half["black", y, x]) == 32
    cut = gp.Equation(m, "cut", domain=s)
    cut[s] = (
        gp.Sum((y, x), old[s, y, x] * (1 - half["black", y, x])) >= gp.Number(1).where[gp.Sum((y, x), old[s, y, x]) > 0]
    )

    split = gp.Model(m, "split", equations=m.getEquations(), problem="MIP", sense=gp.Sense.FEASIBILITY)
    found = set()
    for label in s.toList():
        split.solve()
        assert split.status == gp.ModelStatus.OptimalGlobal
        halves = {k: set() for k in h.toList()}
        for (k, a, b), level in half.toDict().items():
            if level > 0.5:
                halves[k].add((int(a), int(b)))
        assert len(halves["black"]) == 32 and connected(halves["black"]) and connected(halves["white"])
        found.add(tuple(sorted(halves["black"])))
        old[label, y, x] = gp.math.Round(half.l["black", y, x])
    return {"solutions": len(found)}


if __name__ == "__main__":
    print(solve())
