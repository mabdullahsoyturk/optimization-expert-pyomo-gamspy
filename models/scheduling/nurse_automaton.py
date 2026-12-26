"""Nurse roster given by a finite automaton (automation.py).

The automaton allows at most three shifts in a row and no second night after a first one. AddAutomaton becomes a path
through the states: one transition per nurse and day, and every day starts in the state in which the day before ended.
Every day needs a nurse in the day and in the night shift.
"""

import gamspy as gp

NURSES, DAYS = 3, 14
SHIFT = {1: "Day", 2: "Night", 3: "Off"}
TRANSITIONS = [  # state, shift, next state
    (1, 3, 1), (1, 1, 2), (1, 2, 3), (2, 3, 1), (2, 1, 4), (2, 2, 4), (3, 1, 4), (3, 3, 1), (4, 1, 6), (4, 3, 1),
    (4, 2, 6), (5, 1, 6), (5, 3, 1), (6, 3, 1),
]  # fmt: skip
INITIAL, FINAL = "q1", ["q1", "q2", "q3", "q4"]


def solve():
    m = gp.Container()
    d = gp.Set(m, "d", records=[f"d{k + 1}" for k in range(DAYS)], description="days")
    i = gp.Set(m, "i", records=[f"nurse{k + 1}" for k in range(NURSES)])
    q = gp.Set(m, "q", records=[f"q{k}" for k in range(1, 7)], description="states")
    s = gp.Set(m, "s", records=list(SHIFT.values()), description="shifts")
    q2 = gp.Alias(m, "q2", q)
    step = gp.Set(m, "step", domain=[q, s, q], records=[(f"q{a}", SHIFT[b], f"q{c}") for a, b, c in TRANSITIONS])
    final = gp.Set(m, "final", domain=q, records=FINAL)
    needed = gp.Set(m, "needed", domain=s, records=["Day", "Night"])

    x = gp.Variable(m, "x", type="binary", domain=[i, d, q, s, q], description="transition of the nurse on day d")
    begin = gp.Equation(m, "begin", domain=i)
    begin[i] = gp.Sum(step[INITIAL, s, q2], x[i, "d1", INITIAL, s, q2]) == 1
    one_step = gp.Equation(m, "one_step", domain=[i, d])
    one_step[i, d] = gp.Sum(step[q, s, q2], x[i, d, q, s, q2]) == 1
    flow = gp.Equation(m, "flow", domain=[i, d, q])
    flow[i, d, q].where[gp.Ord(d) > 1] = gp.Sum(step[q2, s, q], x[i, d.lag(1), q2, s, q]) == gp.Sum(
        step[q, s, q2], x[i, d, q, s, q2]
    )
    accept = gp.Equation(m, "accept", domain=i)
    accept[i] = gp.Sum(step[q, s, q2].where[final[q2]], x[i, f"d{DAYS}", q, s, q2]) == 1
    cover = gp.Equation(m, "cover", domain=[d, s])
    cover[d, needed[s]] = gp.Sum([i, step[q, s, q2]], x[i, d, q, s, q2]) >= 1

    model = gp.Model(m, "roster", equations=m.getEquations(), problem="MIP", sense=gp.Sense.FEASIBILITY)
    model.solve()
    feasible = model.status in (gp.ModelStatus.OptimalGlobal, gp.ModelStatus.Integer)
    assert feasible, model.status

    shift = {(a, b): c for (a, b, _, c, _), v in x.toDict().items() if v > 0.5}
    roster = [[shift[f"nurse{a + 1}", f"d{k + 1}"] for k in range(DAYS)] for a in range(NURSES)]
    following = {(a, SHIFT[b]): c for a, b, c in TRANSITIONS}
    for row in roster:  # replay the automaton
        state = 1
        for name in row:
            state = following[state, name]
        assert f"q{state}" in FINAL
    assert all({"Day", "Night"} <= set(day) for day in zip(*roster))
    return {"feasible": feasible, "roster": roster}


if __name__ == "__main__":
    print(solve())
