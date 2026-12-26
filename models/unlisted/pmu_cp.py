"""Fewest measurement units that observe every bus of a power grid (PMU_CP.py, pmu_data.py).

A unit observes its bus and all neighbours. Upstream solves MATPOWER networks with up to 82000 buses; the ones with
at most 1000 buses are stored in data/pmu_cases.json.
"""

import json
from pathlib import Path

import gamspy as gp

DATA = Path(__file__).resolve().parents[2] / "data" / "pmu_cases.json"


def solve():
    cases = json.loads(DATA.read_text())
    buses = sorted({b for lines in cases for line in lines for b in line})
    m = gp.Container()
    b = gp.Set(m, "b", records=buses, description="bus numbers of all networks")
    k = gp.Alias(m, "k", b)
    observes = gp.Set(m, "observes", domain=[b, k], description="a unit at k observes b")
    bus = gp.Set(m, "bus", domain=b, description="buses of the network")
    install = gp.Variable(m, "install", "binary", b)
    observed = gp.Equation(m, "observed", domain=b)
    observed[bus[b]] = gp.Sum(observes[b, k], install[k]) >= 1
    placement = gp.Model(
        m,
        "placement",
        equations=[observed],
        problem="MIP",
        sense=gp.Sense.MIN,
        objective=gp.Sum(bus[b], install[b]),
    )
    units = []
    for lines in cases:
        used = {x for line in lines for x in line}
        bus.setRecords(sorted(used))
        pairs = {(x, x) for x in used} | {pair for x, y in lines for pair in ((x, y), (y, x))}
        observes.setRecords(sorted(pairs))
        placement.solve(options=gp.Options(relative_optimality_gap=0, threads=2))
        assert placement.status == gp.ModelStatus.OptimalGlobal
        units.append([len(used), round(placement.objective_value)])
    return {"units": units}


if __name__ == "__main__":
    print(solve())
