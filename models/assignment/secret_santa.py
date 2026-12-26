"""Secret Santa as a round trip through all persons (Secret_Santa_Circuit_Advanced_CP.ipynb).

The first solve minimizes the length of the trip, the second one forbids gifts within a group. The distances come from
the random layout of the notebook (fixed seed), the groups are the ones it prints. AddCircuit is replaced by degree
constraints and Miller-Tucker-Zemlin constraints.
"""

import json
from pathlib import Path

import gamspy as gp

DATA = Path(__file__).resolve().parents[2] / "data" / "assignment" / "secret_santa.json"
GROUPS = [[2, 11], [7], [0, 5, 9, 13], [4, 12, 14, 15], [1, 3, 6, 8, 10]]


def solve():
    m = gp.Container()
    i = gp.Set(m, "i", records=range(16), description="persons")
    j = gp.Alias(m, "j", i)
    d = gp.Parameter(m, "d", domain=[i, i], records=json.loads(DATA.read_text())["distance"])
    same = gp.Set(m, "same", domain=[i, i], records=[(a, b) for g in GROUPS for a in g for b in g if a != b])
    x = gp.Variable(m, "x", type="binary", domain=[i, i], description="i gives a present to j")
    x.fx[i, i] = 0
    order = gp.Variable(m, "order", type="positive", domain=i)
    order.up[i] = gp.Card(i)

    give = gp.Equation(m, "give", domain=i)
    give[i] = gp.Sum(j, x[i, j]) == 1
    receive = gp.Equation(m, "receive", domain=i)
    receive[i] = gp.Sum(j, x[j, i]) == 1
    follow = gp.Equation(m, "follow", domain=[i, i])
    follow[i, j].where[~i.sameAs(j) & (gp.Ord(j) > 1)] = (
        order[i] - order[j] + gp.Card(i) * x[i, j] + (gp.Card(i) - 2) * x[j, i] <= gp.Card(i) - 1
    )
    model = gp.Model(
        m, "santa", equations=m.getEquations(), problem="MIP", sense="min", objective=gp.Sum([i, j], d[i, j] * x[i, j])
    )

    def run():
        model.solve(options=gp.Options(relative_optimality_gap=0, threads=4, time_limit=600))
        assert model.status == gp.ModelStatus.OptimalGlobal, model.status
        gift = {a: b for (a, b), v in x.toDict().items() if v > 0.5}
        trip = ["0"]
        while gift[trip[-1]] != "0":
            trip.append(gift[trip[-1]])
        assert len(trip) == 16
        return round(model.objective_value), trip

    objective, trip = run()
    x.fx[i, j].where[same[i, j]] = 0
    objective_groups, trip_groups = run()
    return {"objective": objective, "trip": trip, "objective_groups": objective_groups, "trip_groups": trip_groups}


if __name__ == "__main__":
    print(solve())
