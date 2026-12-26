"""Shift scheduling with soft constraints (shift_scheduling_CP.ipynb, after the OR-Tools sample
shift_scheduling_sat.py).

Eight employees get one of the shifts off (O), morning (M), afternoon (A) and night (N) for three weeks. Runs of shifts,
weekly sums, transitions and overstaffing are penalized. The Boolean clauses of CP-SAT are written as linear
inequalities.
"""

import gamspy as gp

EMPLOYEES, WEEKS = 8, 3
SHIFTS = ["O", "M", "A", "N"]
FIXED = [  # shift on the first days
    ("e0", "O", 0), ("e1", "O", 0), ("e2", "M", 0), ("e3", "M", 0), ("e4", "A", 0), ("e5", "A", 0), ("e6", "A", 3),
    ("e7", "N", 0), ("e0", "M", 1), ("e1", "M", 1), ("e2", "A", 1), ("e3", "A", 1), ("e4", "A", 1), ("e5", "O", 1),
    ("e6", "O", 1), ("e7", "N", 1),
]  # fmt: skip
REQUESTS = [("e3", "O", 5, -2), ("e5", "N", 10, -2), ("e2", "N", 4, 4)]  # negative cost: wanted
RUNS = {  # shift: penalties for a run of exactly this length, longest allowed run
    "O": ({}, 2),
    "N": ({1: 20, 4: 5}, 4),
}
WEEKLY = {  # shift: smallest, wanted from, penalty below, wanted to, largest, penalty above
    "O": (1, 2, 7, 2, 3, 4),
    "N": (0, 1, 3, 4, 4, 0),
}
PENALIZED_TRANSITIONS = [("A", "N", 4)]
FORBIDDEN_TRANSITIONS = [("N", "M")]
DEMAND = [(2, 3, 1), (2, 3, 1), (2, 2, 2), (2, 3, 1), (2, 2, 2), (1, 2, 3), (1, 3, 1)]  # M, A, N from Monday on
OVERSTAFFING = {"M": 2, "A": 2, "N": 5}


def solve():
    days = range(7 * WEEKS)
    m = gp.Container()
    d = gp.Set(m, "d", records=[f"d{k}" for k in days], description="days")
    d2 = gp.Alias(m, "d2", d)
    w = gp.Set(m, "w", records=[f"w{k}" for k in range(WEEKS)], description="weeks")
    in_week = gp.Set(m, "in_week", domain=[w, d], records=[(f"w{k // 7}", f"d{k}") for k in days])
    e = gp.Set(m, "e", records=[f"e{k}" for k in range(EMPLOYEES)], description="employees")
    s = gp.Set(m, "s", records=SHIFTS, description="shifts")
    s2 = gp.Alias(m, "s2", s)
    weekly = gp.Set(m, "weekly", domain=s, records=list(WEEKLY))
    runs = [(shift, length, cost) for shift, (penalties, _) in RUNS.items() for length, cost in penalties.items()]
    r = gp.Set(m, "r", records=[f"run{length}" for length in range(1, 5)], description="run lengths")
    run_cost = gp.Parameter(m, "run_cost", domain=[s, r], records=[(shift, f"run{q}", c) for shift, q, c in runs])
    longest = gp.Parameter(m, "longest", domain=s, records=[(shift, v[1]) for shift, v in RUNS.items()])
    request = gp.Parameter(m, "request", domain=[e, s, d], records=[(a, b, f"d{k}", c) for a, b, k, c in REQUESTS])
    want_low = gp.Parameter(m, "want_low", domain=s, records=[(k, v[1]) for k, v in WEEKLY.items()])
    cost_low = gp.Parameter(m, "cost_low", domain=s, records=[(k, v[2]) for k, v in WEEKLY.items()])
    want_high = gp.Parameter(m, "want_high", domain=s, records=[(k, v[3]) for k, v in WEEKLY.items()])
    cost_high = gp.Parameter(m, "cost_high", domain=s, records=[(k, v[5]) for k, v in WEEKLY.items()])
    change_cost = gp.Parameter(m, "change_cost", domain=[s, s], records=PENALIZED_TRANSITIONS)
    forbidden = gp.Set(m, "forbidden", domain=[s, s], records=FORBIDDEN_TRANSITIONS)
    demand = gp.Parameter(
        m, "demand", domain=[s, d], records=[(SHIFTS[q + 1], f"d{k}", DEMAND[k % 7][q]) for k in days for q in range(3)]
    )
    excess_cost = gp.Parameter(m, "excess_cost", domain=s, records=list(OVERSTAFFING.items()))

    work = gp.Variable(m, "work", type="binary", domain=[e, s, d])
    for employee, shift, day in FIXED:
        work.fx[employee, shift, f"d{day}"] = 1
    bad_run = gp.Variable(
        m, "bad_run", type="positive", domain=[e, s, r, d], description="penalized run starts on day d"
    )
    total = gp.Variable(m, "total", type="positive", domain=[e, s, w], description="shifts per week")
    for shift, v in WEEKLY.items():
        total.lo[e, shift, w], total.up[e, shift, w] = v[0], v[4]
    below = gp.Variable(m, "below", type="positive", domain=[e, s, w])
    above = gp.Variable(m, "above", type="positive", domain=[e, s, w])
    bad_change = gp.Variable(m, "bad_change", type="positive", domain=[e, s, s, d])
    excess = gp.Variable(m, "excess", type="positive", domain=[s, d], description="staff above the demand")

    one_shift = gp.Equation(m, "one_shift", domain=[e, d])
    one_shift[e, d] = gp.Sum(s, work[e, s, d]) == 1
    # a run of length L from day d on: L days with the shift, not on the day before and after
    span = (gp.Ord(d2) >= gp.Ord(d)) & (gp.Ord(d2) < gp.Ord(d) + gp.Ord(r))
    short_or_long = gp.Equation(m, "short_or_long", domain=[e, s, r, d])
    short_or_long[e, s, r, d].where[run_cost[s, r] & (gp.Ord(d) + gp.Ord(r) - 1 <= gp.Card(d))] = (
        work[e, s, d.lag(1)]
        + gp.Sum(d2.where[span], 1 - work[e, s, d2])
        + gp.Sum(d2.where[gp.Ord(d2) == gp.Ord(d) + gp.Ord(r)], work[e, s, d2])
        + bad_run[e, s, r, d]
        >= 1
    )
    max_run = gp.Equation(m, "max_run", domain=[e, s, d])
    max_run[e, s, d].where[longest[s] & (gp.Ord(d) + longest[s] <= gp.Card(d))] = (
        gp.Sum(d2.where[(gp.Ord(d2) >= gp.Ord(d)) & (gp.Ord(d2) <= gp.Ord(d) + longest[s])], work[e, s, d2])
        <= longest[s]
    )
    week_total = gp.Equation(m, "week_total", domain=[e, s, w])
    week_total[e, weekly[s], w] = total[e, s, w] == gp.Sum(in_week[w, d], work[e, s, d])
    week_low = gp.Equation(m, "week_low", domain=[e, s, w])
    week_low[e, weekly[s], w] = below[e, s, w] >= want_low[s] - total[e, s, w]
    week_high = gp.Equation(m, "week_high", domain=[e, s, w])
    week_high[e, weekly[s], w] = above[e, s, w] >= total[e, s, w] - want_high[s]
    change = gp.Equation(m, "change", domain=[e, s, s, d])
    change[e, s, s2, d].where[change_cost[s, s2] & (gp.Ord(d) < gp.Card(d))] = (
        work[e, s, d] + work[e, s2, d.lead(1)] <= 1 + bad_change[e, s, s2, d]
    )
    no_change = gp.Equation(m, "no_change", domain=[e, s, s, d])
    no_change[e, forbidden[s, s2], d].where[gp.Ord(d) < gp.Card(d)] = work[e, s, d] + work[e, s2, d.lead(1)] <= 1
    cover = gp.Equation(m, "cover", domain=[s, d])
    cover[s, d].where[demand[s, d]] = gp.Sum(e, work[e, s, d]) == demand[s, d] + excess[s, d]

    model = gp.Model(
        m,
        "shifts",
        equations=m.getEquations(),
        problem="MIP",
        sense="min",
        objective=gp.Sum([e, s, d], request[e, s, d] * work[e, s, d])
        + gp.Sum([e, s, r, d], run_cost[s, r] * bad_run[e, s, r, d])
        + gp.Sum([e, weekly[s], w], cost_low[s] * below[e, s, w] + cost_high[s] * above[e, s, w])
        + gp.Sum([e, s, s2, d], change_cost[s, s2] * bad_change[e, s, s2, d])
        + gp.Sum([s, d], excess_cost[s] * excess[s, d]),
    )
    model.solve(options=gp.Options(relative_optimality_gap=0, threads=4, time_limit=600))
    assert model.status == gp.ModelStatus.OptimalGlobal, model.status
    chosen = {(a, c): b for (a, b, c), v in work.toDict().items() if v > 0.5}
    roster = {f"e{k}": "".join(chosen[f"e{k}", f"d{q}"] for q in days) for k in range(EMPLOYEES)}
    return {"objective": round(model.objective_value), "roster": roster}


if __name__ == "__main__":
    print(solve())
