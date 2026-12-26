"""Order nine pieces so that five players spend little time at the rehearsal (rehearsal.py).

The no-overlap constraint becomes an order binary per pair of pieces. The time a player waits is limited to 5 units.
"""

import gamspy as gp

DURATION = [2, 4, 1, 3, 3, 2, 5, 7, 6]
PLAYS = [
    [1, 1, 0, 1, 0, 1, 1, 0, 1],
    [1, 1, 0, 1, 1, 1, 0, 1, 0],
    [1, 1, 0, 0, 0, 0, 1, 1, 0],
    [1, 0, 0, 0, 1, 1, 0, 0, 1],
    [0, 0, 1, 0, 1, 1, 1, 1, 0],
]


def solve(horizon=36, latest=50, waiting=5):
    m = gp.Container()
    p = gp.Set(m, "p", records=range(1, 10), description="pieces")
    q = gp.Alias(m, "q", p)
    i = gp.Set(m, "i", records=[f"player{k}" for k in range(1, 6)], description="players")
    duration = gp.Parameter(m, "duration", domain=p, records=list(enumerate(DURATION, 1)))
    plays = gp.Set(
        m,
        "plays",
        domain=[i, p],
        records=[(f"player{a}", b) for a, row in enumerate(PLAYS, 1) for b, v in enumerate(row, 1) if v],
    )
    start = gp.Variable(m, "start", "positive", p)
    arrive = gp.Variable(m, "arrive", "positive", i)
    depart = gp.Variable(m, "depart", "positive", i)
    before = gp.Variable(m, "before", "binary", [p, q], description="p is rehearsed before q")
    start.up[p] = horizon - duration[p]
    arrive.up[i] = latest
    depart.up[i] = latest
    apart = gp.Equation(m, "apart", domain=[p, q])
    apart[p, q].where[~p.sameAs(q)] = start[p] + duration[p] <= start[q] + horizon * (1 - before[p, q])
    one_order = gp.Equation(m, "one_order", domain=[p, q])
    one_order[p, q].where[p.val < q.val] = before[p, q] + before[q, p] == 1
    early = gp.Equation(m, "early", domain=[i, p])
    early[plays[i, p]] = arrive[i] <= start[p]
    late = gp.Equation(m, "late", domain=[i, p])
    late[plays[i, p]] = depart[i] >= start[p] + duration[p]
    patience = gp.Equation(m, "patience", domain=i)
    patience[i] = depart[i] - arrive[i] - gp.Sum(plays[i, p], duration[p]) <= waiting
    rehearsal = gp.Model(
        m,
        "rehearsal",
        equations=m.getEquations(),
        problem="MIP",
        sense=gp.Sense.MIN,
        objective=gp.Sum(i, depart[i] - arrive[i]),
    )
    rehearsal.solve(options=gp.Options(relative_optimality_gap=0, threads=4))
    assert rehearsal.status == gp.ModelStatus.OptimalGlobal
    order = sorted(start.toDict(), key=start.toDict().get)
    return {"objective": rehearsal.objective_value, "order": [int(k) for k in order]}


if __name__ == "__main__":
    print(solve())
