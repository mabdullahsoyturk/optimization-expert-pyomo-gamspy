"""Maximum path sum through a triangle, Project Euler 18 (maxpasssum.py).

Also covers maxpasssum_visual.py and maxpasssum_visual_multi.py.

Upstream closes the path to a circuit; because arcs only go down, flow conservation is enough. The third script also
finds the minimum and some path whose sum lies between 1.5 times the minimum and 0.8 times the maximum.
"""

import gamspy as gp

TRIANGLE = [
    [75],
    [95, 64],
    [17, 47, 82],
    [18, 35, 87, 10],
    [20, 4, 82, 47, 65],
    [19, 1, 23, 75, 3, 34],
    [88, 2, 77, 73, 7, 63, 67],
    [99, 65, 4, 28, 6, 16, 70, 92],
    [41, 41, 26, 56, 83, 40, 80, 70, 33],
    [41, 48, 72, 33, 47, 32, 37, 16, 94, 29],
    [53, 71, 44, 65, 25, 43, 91, 52, 97, 51, 14],
    [70, 11, 33, 28, 77, 73, 17, 78, 39, 68, 17, 57],
    [91, 71, 52, 38, 17, 14, 91, 43, 58, 50, 27, 29, 48],
    [63, 66, 4, 68, 89, 53, 67, 30, 73, 16, 69, 87, 40, 31],
    [4, 62, 98, 27, 23, 9, 70, 98, 73, 93, 38, 53, 60, 4, 23],
]


def solve():
    size = len(TRIANGLE)
    m = gp.Container()
    r = gp.Set(m, "r", records=range(1, size + 1), description="rows")
    c = gp.Alias(m, "c", r)
    value = gp.Parameter(
        m,
        "value",
        domain=[r, c],
        records=[(a, b, v) for a, row in enumerate(TRIANGLE, 1) for b, v in enumerate(row, 1)],
    )
    low = gp.Parameter(m, "low")
    high = gp.Parameter(m, "high", records=20000)

    on = gp.Variable(m, "on", "binary", [r, c], description="cell is on the path")
    left = gp.Variable(m, "left", "binary", [r, c], description="step from (r, c) to (r+1, c)")
    right = gp.Variable(m, "right", "binary", [r, c], description="step from (r, c) to (r+1, c+1)")
    on.fx[r, c].where[c.val > r.val] = 0

    one_end = gp.Equation(m, "one_end", description="one cell of the last row ends the path")
    one_end[...] = gp.Sum(gp.Domain(r, c).where[r.last], on[r, c]) == 1
    leave = gp.Equation(m, "leave", domain=[r, c])
    leave[r, c].where[~r.last] = left[r, c] + right[r, c] == on[r, c]
    enter = gp.Equation(m, "enter", domain=[r, c])
    enter[r, c].where[~r.first] = left[r.lag(1), c] + right[r.lag(1), c.lag(1)] == on[r, c]
    total = gp.Sum((r, c), value[r, c] * on[r, c])
    at_least = gp.Equation(m, "at_least")
    at_least[...] = total >= low
    at_most = gp.Equation(m, "at_most")
    at_most[...] = total <= high

    def optimize(name, sense, objective=None):
        path = gp.Model(m, name, equations=m.getEquations(), problem="MIP", sense=sense, objective=objective)
        path.solve(options=gp.Options(relative_optimality_gap=0))
        assert path.status == gp.ModelStatus.OptimalGlobal
        cells = sorted((int(a), int(b)) for (a, b), level in on.toDict().items() if level > 0.5)
        assert [a for a, _ in cells] == list(range(1, size + 1))
        return sum(TRIANGLE[a - 1][b - 1] for a, b in cells)

    maximum = optimize("longest", gp.Sense.MAX, total)
    minimum = optimize("shortest", gp.Sense.MIN, total)
    low[...] = int(1.5 * minimum)
    high[...] = int(0.8 * maximum)
    between = optimize("between", gp.Sense.FEASIBILITY)
    return {"maximum": maximum, "minimum": minimum, "between": between}


if __name__ == "__main__":
    print(solve())
