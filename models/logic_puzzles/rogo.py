"""ROGO: a loop of given length through the cells with the largest sum (ROGO_of_AddCircuit_Advanced_CP.ipynb).

The circuit constraint is replaced by degree equations and subtour cuts that are added until one loop is left.
"""

import gamspy as gp
from _tours import tours

GRID = [  # -1 marks a cell that cannot be used
    [4, 7, 0, 0, 0, 0, 3],
    [0, 0, 0, 0, 3, 0, 4],
    [0, 0, 4, 0, 7, 0, 0],
    [7, 0, 3, 0, 0, 0, 0],
    [-1, -1, -1, 0, 3, 0, 0],
    [-1, -1, 0, 7, 0, 0, 7],
    [-1, -1, 0, 0, 0, 4, -1],
    [-1, 4, 4, 0, 0, 0, -1],
    [-1, 0, 0, 0, 0, 3, -1],
    [0, 0, 3, 0, 4, -1, -1],
    [3, 0, 0, 0, 0, -1, -1],
    [7, 0, 7, 4, -1, -1, -1],
]
LENGTH = 16


def solve():
    value = {(a, b): v for a, row in enumerate(GRID) for b, v in enumerate(row) if v >= 0}
    m = gp.Container()
    i = gp.Set(m, "i", records=[f"r{a}c{b}" for a, b in value], description="usable cells")
    j = gp.Alias(m, "j", i)
    k = gp.Set(m, "k", records=[f"k{n}" for n in range(500)], description="subtours")
    near = gp.Set(
        m,
        "near",
        domain=[i, j],
        records=[
            (f"r{a}c{b}", f"r{a + da}c{b + db}")
            for a, b in value
            for da, db in ((0, 1), (1, 0), (0, -1), (-1, 0))
            if (a + da, b + db) in value
        ],
    )
    points = gp.Parameter(m, "points", domain=i, records=[(f"r{a}c{b}", v) for (a, b), v in value.items()])
    inside = gp.Set(m, "inside", domain=[k, i], description="cells of subtour k")

    x = gp.Variable(m, "x", "binary", [i, j], description="the loop goes from i to j")
    visit = gp.Variable(m, "visit", "binary", i)
    leave = gp.Equation(m, "leave", domain=i)
    leave[i] = gp.Sum(near[i, j], x[i, j]) == visit[i]
    enter = gp.Equation(m, "enter", domain=i)
    enter[i] = gp.Sum(near[j, i], x[j, i]) == visit[i]
    length = gp.Equation(m, "length")
    length[...] = gp.Sum(near, x[near]) == LENGTH
    subtour = gp.Equation(m, "subtour", domain=k)
    subtour[k].where[gp.Sum(inside[k, i], 1) > 0] = (
        gp.Sum(near[i, j].where[inside[k, i] & inside[k, j]], x[i, j]) <= gp.Sum(inside[k, i], 1) - 1
    )

    rogo = gp.Model(
        m,
        "rogo",
        equations=m.getEquations(),
        problem="MIP",
        sense=gp.Sense.MAX,
        objective=gp.Sum(i, points[i] * visit[i]),
    )
    cuts = []
    while True:
        rogo.solve(options=gp.Options(relative_optimality_gap=0, threads=2))
        assert rogo.status == gp.ModelStatus.OptimalGlobal
        loops = tours([arc for arc, level in x.toDict().items() if level > 0.5])
        if len(loops) == 1:
            return {"objective": rogo.objective_value, "loop": loops[0]}
        cuts += loops
        inside.setRecords([(f"k{n}", cell) for n, loop in enumerate(cuts) for cell in loop])


if __name__ == "__main__":
    print(solve())
