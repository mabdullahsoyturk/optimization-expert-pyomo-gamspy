"""Numberlink: join equal letters by paths that do not share cells (Numberlink-V3-Git.ipynb).

One unit-capacity flow per letter connects its cells; the number of used cells is minimized.
"""

import csv
from pathlib import Path

import gamspy as gp

DATA = Path(__file__).resolve().parents[2] / "data" / "numberlinkv2.csv"


def solve():
    grid = [row[0] for row in list(csv.reader(DATA.open()))[1:]]
    n = len(grid)
    letters = [(f"r{a}c{b}", s) for a, row in enumerate(grid) for b, s in enumerate(row) if s != "."]
    first = {s: cell for cell, s in reversed(letters)}

    m = gp.Container()
    i = gp.Set(m, "i", records=[f"r{a}c{b}" for a in range(n) for b in range(n)], description="cells")
    j = gp.Alias(m, "j", i)
    s = gp.Set(m, "s", records=sorted(first), description="letters")
    near = gp.Set(
        m,
        "near",
        domain=[i, j],
        records=[
            (f"r{a}c{b}", f"r{a + da}c{b + db}")
            for a in range(n)
            for b in range(n)
            for da, db in ((0, 1), (1, 0), (0, -1), (-1, 0))
            if 0 <= a + da < n and 0 <= b + db < n
        ],
    )
    start = gp.Set(m, "start", domain=[i, s], records=[(cell, letter) for letter, cell in first.items()])
    given = gp.Set(m, "given", domain=[i, s], records=letters)

    assign = gp.Variable(m, "assign", "binary", [i, s], description="cell i is on the path of letter s")
    flow = gp.Variable(m, "flow", "positive", [i, j, s])
    source = gp.Variable(m, "source", "positive", [i, s])
    flow.up[i, j, s] = 1
    source.up[i, s] = gp.Number(1).where[start[i, s]]
    assign.fx[given] = 1

    one_letter = gp.Equation(m, "one_letter", domain=i)
    one_letter[i] = gp.Sum(s, assign[i, s]) <= 1
    balance = gp.Equation(m, "balance", domain=[i, s])
    balance[i, s] = source[i, s] - assign[i, s] / n**2 == gp.Sum(near[i, j], flow[i, j, s] - flow[j, i, s])
    leave = gp.Equation(m, "leave", domain=[i, j, s])
    leave[near[i, j], s] = flow[i, j, s] <= assign[i, s]
    enter = gp.Equation(m, "enter", domain=[i, j, s])
    enter[near[i, j], s] = flow[i, j, s] <= assign[j, s]

    numberlink = gp.Model(
        m,
        "numberlink",
        equations=m.getEquations(),
        problem="MIP",
        sense=gp.Sense.MIN,
        objective=gp.Sum((i, s), assign[i, s]),
    )
    numberlink.solve(options=gp.Options(relative_optimality_gap=0))
    assert numberlink.status == gp.ModelStatus.OptimalGlobal
    letter = {cell: k for (cell, k), level in assign.toDict().items() if level > 0.5}
    solution = ["".join(letter.get(f"r{a}c{b}", ".") for b in range(n)) for a in range(n)]
    return {"objective": numberlink.objective_value, "grid": solution}


if __name__ == "__main__":
    print(solve())
