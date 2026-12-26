"""Tower (skyscraper) puzzle: latin square with the number of towers visible from each side.

Upstream compares the heights of two cells through conditional constraints; here they are big-M rows. A tower is
visible from a side exactly if it is higher than all towers in front of it.
"""

import gamspy as gp


def build(top, bottom, left, right):
    """Build the model for the clues; rows are counted from the top, columns from the left."""
    n = len(top)
    m = gp.Container()
    v = gp.Set(m, "v", records=range(1, n + 1), description="rows, columns and heights")
    r, c, r2, c2 = (gp.Alias(m, name, v) for name in ("r", "c", "r2", "c2"))
    d = gp.Set(m, "d", records=["top", "bottom", "left", "right"], description="sides")
    clue = gp.Parameter(
        m,
        "clue",
        domain=[d, v],
        records=[
            (side, k, count)
            for side, counts in (("top", top), ("bottom", bottom), ("left", left), ("right", right))
            for k, count in enumerate(counts, 1)
        ],
    )
    front = gp.Set(m, "front", domain=[d, r, c, r2, c2], description="(r2, c2) hides (r, c) from side d if higher")
    front["top", r, c, r2, c2] = c.sameAs(c2) & (r2.val < r.val)
    front["bottom", r, c, r2, c2] = c.sameAs(c2) & (r2.val > r.val)
    front["left", r, c, r2, c2] = r.sameAs(r2) & (c2.val < c.val)
    front["right", r, c, r2, c2] = r.sameAs(r2) & (c2.val > c.val)
    pair = gp.Set(m, "pair", domain=[r, c, r2, c2], description="two cells of one line")
    pair[r, c, r2, c2] = gp.Sum(d.where[front[d, r, c, r2, c2]], 1) > 0

    x = gp.Variable(m, "x", "binary", [r, c, v], description="cell (r, c) has height v")
    higher = gp.Variable(m, "higher", "binary", [r, c, r2, c2], description="(r, c) is higher than (r2, c2)")
    visible = gp.Variable(m, "visible", "binary", [d, r, c])

    one_height = gp.Equation(m, "one_height", domain=[r, c])
    one_height[r, c] = gp.Sum(v, x[r, c, v]) == 1
    row = gp.Equation(m, "row", domain=[r, v])
    row[r, v] = gp.Sum(c, x[r, c, v]) == 1
    column = gp.Equation(m, "column", domain=[c, v])
    column[c, v] = gp.Sum(r, x[r, c, v]) == 1
    compare = gp.Equation(m, "compare", domain=[r, c, r2, c2])
    compare[pair[r, c, r2, c2]] = gp.Sum(v, v.val * (x[r, c, v] - x[r2, c2, v])) >= 1 - n * (1 - higher[r, c, r2, c2])
    one_is_higher = gp.Equation(m, "one_is_higher", domain=[r, c, r2, c2])
    one_is_higher[pair[r, c, r2, c2]] = higher[r, c, r2, c2] + higher[r2, c2, r, c] == 1
    if_visible = gp.Equation(m, "if_visible", domain=[d, r, c, r2, c2])
    if_visible[front[d, r, c, r2, c2]] = visible[d, r, c] <= higher[r, c, r2, c2]
    if_hidden = gp.Equation(m, "if_hidden", domain=[d, r, c])
    if_hidden[d, r, c] = visible[d, r, c] >= 1 - gp.Sum(front[d, r, c, r2, c2], 1 - higher[r, c, r2, c2])
    count_column = gp.Equation(m, "count_column", domain=[d, c])
    count_column[d, c].where[d.sameAs("top") | d.sameAs("bottom")] = gp.Sum(r, visible[d, r, c]) == clue[d, c]
    count_row = gp.Equation(m, "count_row", domain=[d, r])
    count_row[d, r].where[d.sameAs("left") | d.sameAs("right")] = gp.Sum(c, visible[d, r, c]) == clue[d, r]

    tower = gp.Model(m, "tower", equations=m.getEquations(), problem="MIP", sense=gp.Sense.FEASIBILITY)
    return tower, x


def grid(levels):
    height = {(int(a), int(b)): int(k) for (a, b, k), level in levels.items() if level > 0.5}
    size = range(1, max(height)[0] + 1)
    return [[height[a, b] for b in size] for a in size]
