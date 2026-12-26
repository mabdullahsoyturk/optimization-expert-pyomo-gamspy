"""Assigning tasks to workers, with pairs of tasks for two different workers (Pairing CP.ipynb).

The two tasks of a pair need different workers, and every pair of workers that shares a pair of tasks costs 100. Costs,
durations and pairs are the random values printed in the notebook.
"""

import json
from pathlib import Path

import gamspy as gp

DATA = Path(__file__).resolve().parents[2] / "data" / "assignment" / "pairing.json"
DURATION = [9, 12, 3, 15, 6, 6, 15, 15, 9, 21]
PAIRS = [(7, 1), (9, 3), (2, 4)]
MAX_TIME, COUPLE_COST = 100, 100


def solve():
    costs = json.loads(DATA.read_text())["costs"]
    m = gp.Container()
    w = gp.Set(m, "w", records=[f"w{k}" for k in range(len(costs))], description="workers")
    v = gp.Alias(m, "v", w)
    t = gp.Set(m, "t", records=[f"task{k}" for k in range(len(DURATION))], description="tasks")
    t2 = gp.Alias(m, "t2", t)
    pair = gp.Set(m, "pair", domain=[t, t], records=[(f"task{a}", f"task{b}") for a, b in PAIRS])
    cost = gp.Parameter(
        m,
        "cost",
        domain=[w, t],
        records=[(f"w{a}", f"task{b}", c) for a, row in enumerate(costs) for b, c in enumerate(row)],
    )
    duration = gp.Parameter(m, "duration", domain=t, records=[(f"task{k}", d) for k, d in enumerate(DURATION)])
    x = gp.Variable(m, "x", type="binary", domain=[w, t])
    coupled = gp.Variable(m, "coupled", type="binary", domain=[w, w], description="workers share a pair of tasks")

    one = gp.Equation(m, "one", domain=t)
    one[t] = gp.Sum(w, x[w, t]) == 1
    time = gp.Equation(m, "time", domain=w)
    time[w] = gp.Sum(t, duration[t] * x[w, t]) <= MAX_TIME
    different = gp.Equation(m, "different", domain=[w, t, t])
    different[w, pair[t, t2]] = x[w, t] + x[w, t2] <= 1
    couple_1 = gp.Equation(m, "couple_1", domain=[w, w, t, t])
    couple_1[w, v, pair[t, t2]].where[gp.Ord(w) > gp.Ord(v)] = coupled[w, v] >= x[w, t] + x[v, t2] - 1
    couple_2 = gp.Equation(m, "couple_2", domain=[w, w, t, t])
    couple_2[w, v, pair[t, t2]].where[gp.Ord(w) > gp.Ord(v)] = coupled[w, v] >= x[v, t] + x[w, t2] - 1
    model = gp.Model(
        m,
        "pairing",
        equations=m.getEquations(),
        problem="MIP",
        sense="min",
        objective=gp.Sum([w, t], cost[w, t] * x[w, t]) + COUPLE_COST * gp.Sum([w, v], coupled[w, v]),
    )
    model.solve(options=gp.Options(relative_optimality_gap=0, threads=4))
    assert model.status == gp.ModelStatus.OptimalGlobal
    return {
        "objective": round(model.objective_value, 6),
        "worker": {b: a for (a, b), value in x.toDict().items() if value > 0.5},
    }


if __name__ == "__main__":
    print(solve())
