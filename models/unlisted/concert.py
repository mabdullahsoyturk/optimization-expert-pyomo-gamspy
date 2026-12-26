"""Assign concerts with fixed times to halls to maximize the revenue (concert.py).

The no-overlap constraint of a hall becomes one row per start time: at most one of the concerts that run at that time
is in the hall. A hall must be large enough for the concert.
"""

import json
from pathlib import Path

import gamspy as gp

DATA = Path(__file__).resolve().parents[2] / "data" / "concert.json"


def solve():
    data = json.loads(DATA.read_text())
    concerts = [f"c{k}" for k in range(len(data["price"]))]
    m = gp.Container()
    c = gp.Set(m, "c", records=concerts, description="concerts")
    t = gp.Alias(m, "t", c)
    h = gp.Set(m, "h", records=[f"h{k}" for k in range(len(data["capacity"]))], description="halls")
    start, end, price, need = (
        gp.Parameter(m, name, domain=c, records=list(zip(concerts, data[key])))
        for name, key in (("start", "start"), ("end", "end"), ("price", "price"), ("need", "requirement"))
    )
    capacity = gp.Parameter(m, "capacity", domain=h, records=[(f"h{k}", v) for k, v in enumerate(data["capacity"])])
    fits = gp.Set(m, "fits", domain=[c, h])
    fits[c, h] = need[c] <= capacity[h]
    runs = gp.Set(m, "runs", domain=[t, c], description="concert c runs when t starts")
    runs[t, c] = (start[c] <= start[t]) & (start[t] < end[c])

    x = gp.Variable(m, "x", "binary", [c, h])
    one_hall = gp.Equation(m, "one_hall", domain=c)
    one_hall[c] = gp.Sum(fits[c, h], x[c, h]) <= 1
    one_concert = gp.Equation(m, "one_concert", domain=[t, h])
    one_concert[t, h] = gp.Sum(runs[t, c].where[fits[c, h]], x[c, h]) <= 1
    concert = gp.Model(
        m,
        "concert",
        equations=m.getEquations(),
        problem="MIP",
        sense=gp.Sense.MAX,
        objective=gp.Sum(fits[c, h], price[c] * x[c, h]),
    )
    concert.solve(options=gp.Options(relative_optimality_gap=0, threads=4))
    assert concert.status == gp.ModelStatus.OptimalGlobal
    return {"objective": concert.objective_value}


if __name__ == "__main__":
    print(solve())
