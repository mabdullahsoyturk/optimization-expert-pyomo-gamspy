"""Shortest paths over the open roads, then a capacitated vehicle routing problem (cyrus_cp.py, cyrus_data.py).

The circuit constraints of the wagons become degree equations with cuts against tours that miss the depot.
"""

import gamspy as gp
from _tours import tours

DEMAND = {0: 0, 1: 25, 2: 30, 3: 20, 4: 35, 5: 10, 6: 15, 7: 20, 8: 15}
ROADS = [
    (0, 1, 12),
    (0, 2, 28),
    (0, 3, 20),
    (0, 4, 30),
    (0, 5, 22),
    (0, 6, 14),
    (1, 4, 20),
    (1, 8, 25),
    (2, 3, 22),
    (2, 5, 18),
    (2, 6, 12),
    (3, 4, 18),
    (3, 5, 25),
    (3, 7, 11),
    (4, 7, 20),
    (4, 8, 14),
    (7, 8, 16),
]
CURSED = {(1, 4), (1, 8), (2, 3), (4, 7)}


def solve(capacity=100):
    m = gp.Container()
    i = gp.Set(m, "i", records=list(DEMAND), description="places; 0 is the depot")
    j, i2 = gp.Alias(m, "j", i), gp.Alias(m, "i2", i)
    w = gp.Set(m, "w", records=["w1", "w2"], description="wagons")
    k = gp.Set(m, "k", records=[f"k{n}" for n in range(200)], description="cuts")
    demand = gp.Parameter(m, "demand", domain=i, records=list(DEMAND.items()))
    safe = [road for road in ROADS if road[:2] not in CURSED]
    road = gp.Parameter(m, "road", domain=[i, j], records=safe + [(b, a, d) for a, b, d in safe])

    # Shortest paths from every place, as one flow problem per place.
    origin = gp.Parameter(m, "origin", domain=i, description="1 for the first place")
    target = gp.Parameter(m, "target", domain=i, description="1 for the last place")
    flow = gp.Variable(m, "flow", "positive", [i, j])
    balance = gp.Equation(m, "balance", domain=i)
    balance[i] = gp.Sum(j.where[road[i, j] > 0], flow[i, j] - flow[j, i]) == origin[i] - target[i]
    shortest = gp.Model(
        m,
        "shortest",
        equations=[balance],
        problem="LP",
        sense=gp.Sense.MIN,
        objective=gp.Sum(gp.Domain(i, j).where[road[i, j] > 0], road[i, j] * flow[i, j]),
    )
    distance = {(a, b): d for a, b, d in safe}
    for a in DEMAND:
        for b in DEMAND:
            if a < b and (a, b) not in distance:
                origin.setRecords([(a, 1)])
                target.setRecords([(b, 1)])
                shortest.solve()
                assert shortest.status == gp.ModelStatus.OptimalGlobal
                distance[a, b] = round(shortest.objective_value)
    dist = gp.Parameter(
        m, "dist", domain=[i, j], records=[(*pair, d) for (a, b), d in distance.items() for pair in ((a, b), (b, a))]
    )

    inside = gp.Set(m, "inside", domain=[k, i], description="places of a tour without the depot")
    x = gp.Variable(m, "x", "binary", [i, j, w])
    visit = gp.Variable(m, "visit", "binary", [i, w])
    visit.fx["0", w] = 1
    x.fx[i, i, w] = 0
    once = gp.Equation(m, "once", domain=i)
    once[i].where[~i.first] = gp.Sum(w, visit[i, w]) == 1
    leave = gp.Equation(m, "leave", domain=[i, w])
    leave[i, w] = gp.Sum(j, x[i, j, w]) == visit[i, w]
    enter = gp.Equation(m, "enter", domain=[i, w])
    enter[i, w] = gp.Sum(j, x[j, i, w]) == visit[i, w]
    load = gp.Equation(m, "load", domain=w)
    load[w] = gp.Sum(i, demand[i] * visit[i, w]) <= capacity
    connected = gp.Equation(m, "connected", domain=[k, i, w])
    connected[inside[k, i], w] = (
        gp.Sum(gp.Domain(i2, j).where[inside[k, i2] & ~inside[k, j]], x[i2, j, w]) >= visit[i, w]
    )
    routing = gp.Model(
        m,
        "routing",
        equations=[once, leave, enter, load, connected],
        problem="MIP",
        sense=gp.Sense.MIN,
        objective=gp.Sum((i, j, w), dist[i, j] * x[i, j, w]),
    )
    cuts = []
    while True:
        routing.solve(options=gp.Options(relative_optimality_gap=0, threads=2))
        assert routing.status == gp.ModelStatus.OptimalGlobal
        arcs = [key for key, level in x.toDict().items() if level > 0.5]
        found = {wagon: tours([(a, b) for a, b, v in arcs if v == wagon]) for wagon in w.toList()}
        stray = [tour for parts in found.values() for tour in parts if "0" not in tour]
        if not stray:
            return {
                "objective": routing.objective_value,
                "distances": {f"{a}-{b}": d for (a, b), d in sorted(distance.items())},
                "tours": found,
            }
        cuts += stray
        inside.setRecords([(f"k{n}", place) for n, tour in enumerate(cuts) for place in tour])


if __name__ == "__main__":
    print(solve())
