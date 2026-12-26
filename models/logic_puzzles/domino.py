"""Place dominoes on a 45 x 45 grid with given line sums, as many horizontal ones as possible (domino.ipynb).

A vertical domino adds 1 to its column and to one of its rows, a horizontal one 2 to its row and to one of its columns.
The grid that upstream generates with random seed 0 is stored in data/domino.json.
"""

import json
from pathlib import Path

import gamspy as gp

DATA = Path(__file__).resolve().parents[2] / "data" / "domino.json"


def solve():
    data = json.loads(DATA.read_text())
    n = data["n"]
    m = gp.Container()
    c = gp.Set(m, "c", records=range(1, n + 1), description="columns, and rows from the bottom")
    r = gp.Alias(m, "r", c)
    blocked = gp.Set(m, "blocked", domain=[c, r], records=data["blocks"])
    column_sum = gp.Parameter(m, "column_sum", domain=c, records=list(enumerate(data["columns"], 1)))
    row_sum = gp.Parameter(m, "row_sum", domain=r, records=list(enumerate(reversed(data["rows"]), 1)))

    vertical = gp.Variable(m, "vertical", "binary", [c, r], description="domino on (c, r) and (c, r+1)")
    horizontal = gp.Variable(m, "horizontal", "binary", [c, r], description="domino on (c, r) and (c+1, r)")
    vertical.fx[c, r].where[blocked[c, r] | blocked[c, r.lead(1)] | r.last] = 0
    horizontal.fx[c, r].where[blocked[c, r] | blocked[c.lead(1), r] | c.last] = 0

    columns = gp.Equation(m, "columns", domain=c)
    columns[c] = gp.Sum(r, vertical[c, r] + 2 * horizontal[c.lag(1), r]) == column_sum[c]
    rows = gp.Equation(m, "rows", domain=r)
    rows[r] = gp.Sum(c, vertical[c, r.lag(1)] + 2 * horizontal[c, r]) == row_sum[r]
    cover = gp.Equation(m, "cover", domain=[c, r])
    cover[c, r].where[~blocked[c, r]] = (
        vertical[c, r] + vertical[c, r.lag(1)] + horizontal[c, r] + horizontal[c.lag(1), r] == 1
    )

    domino = gp.Model(
        m,
        "domino",
        equations=m.getEquations(),
        problem="MIP",
        sense=gp.Sense.MAX,
        objective=gp.Sum((c, r), horizontal[c, r]),
    )
    domino.solve(options=gp.Options(relative_optimality_gap=0, threads=2))
    assert domino.status == gp.ModelStatus.OptimalGlobal
    return {"objective": domino.objective_value}


if __name__ == "__main__":
    print(solve())
