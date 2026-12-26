"""Resource-constrained project scheduling (RCPSP_Cummulative_CP.ipynb).

AddCumulative is replaced by a time-indexed formulation: x[i, t] = 1 if task i starts at time t. Start times outside the
earliest and latest start of a task within the horizon are dropped. The notebook has 32 tasks and does not prove the
optimum in its saved run. CPLEX does not prove it for the MIP either, so the first 20 tasks and the end of the project
are used.
"""

import gamspy as gp

TASKS = [  # duration, use of the four resources, successors
    (0, (0, 0, 0, 0), (2, 3, 4, 5, 6, 7, 9, 11, 12, 13)),
    (10, (1, 0, 1, 1), (19, 16, 15, 14)),
    (5, (4, 1, 6, 0), (17, 14, 8)),
    (1, (6, 3, 2, 0), (15, 14)),
    (3, (3, 0, 4, 2), (18, 15, 14)),
    (4, (0, 5, 2, 3), (17, 15, 14)),
    (1, (5, 4, 0, 2), (19, 10)),
    (2, (5, 5, 0, 4), (20, 16)),
    (2, (0, 4, 1, 7), (18, 17)),
    (4, (4, 0, 5, 6), (16,)),
    (6, (2, 5, 0, 2), (17,)),
    (4, (3, 5, 0, 2), (15,)),
    (5, (0, 4, 4, 2), (14,)),
    (6, (1, 3, 0, 2), (21,)),
    (7, (3, 3, 0, 2), (21,)),
    (10, (4, 7, 0, 3), (21,)),
    (1, (0, 4, 1, 2), (21,)),
    (1, (4, 0, 5, 6), (21,)),
    (8, (4, 4, 10, 0), (21,)),
    (8, (9, 0, 4, 4), (21,)),
    (0, (0, 0, 0, 0), ()),
]
CAPACITY, HORIZON = 10, 50


def start_windows():
    """Earliest and latest start of every task without the resource limits."""
    count = len(TASKS)
    early, late = [0] * count, [HORIZON - t[0] for t in TASKS]
    for _ in range(count):
        for i, (duration, _, successors) in enumerate(TASKS):
            for s in successors:
                early[s - 1] = max(early[s - 1], early[i] + duration)
                late[i] = min(late[i], late[s - 1] - duration)
    return early, late


def solve():
    early, late = start_windows()
    tasks = range(len(TASKS))
    m = gp.Container()
    t = gp.Set(m, "t", records=[f"t{k}" for k in range(HORIZON + 1)], description="points in time")
    t2 = gp.Alias(m, "t2", t)
    i = gp.Set(m, "i", records=[f"task{k + 1}" for k in tasks])
    i2 = gp.Alias(m, "i2", i)
    r = gp.Set(m, "r", records=[f"r{k + 1}" for k in range(4)], description="resources")
    before = gp.Set(
        m, "before", domain=[i, i], records=[(f"task{k + 1}", f"task{s}") for k in tasks for s in TASKS[k][2]]
    )
    duration = gp.Parameter(m, "duration", domain=i, records=[(f"task{k + 1}", TASKS[k][0]) for k in tasks])
    use = gp.Parameter(
        m,
        "use",
        domain=[i, r],
        records=[(f"task{k + 1}", f"r{q + 1}", u) for k in tasks for q, u in enumerate(TASKS[k][1])],
    )
    window = gp.Set(
        m,
        "window",
        domain=[i, t],
        records=[(f"task{k + 1}", f"t{s}") for k in tasks for s in range(early[k], late[k] + 1)],
    )
    time = gp.Parameter(m, "time", domain=t)
    time[t] = gp.Ord(t) - 1

    x = gp.Variable(m, "x", type="binary", domain=[i, t], description="task starts at time t")
    end = gp.Variable(m, "end", type="positive", description="end of the project")
    end.up[...] = HORIZON

    once = gp.Equation(m, "once", domain=i)
    once[i] = gp.Sum(window[i, t], x[i, t]) == 1
    precedence = gp.Equation(m, "precedence", domain=[i, i, t], description="i2 starts by t only if i has ended")
    precedence[before[i, i2], t] = gp.Sum(window[i2, t2].where[time[t2] <= time[t]], x[i2, t2]) <= gp.Sum(
        window[i, t2].where[time[t2] + duration[i] <= time[t]], x[i, t2]
    )
    capacity = gp.Equation(m, "capacity", domain=[r, t])
    capacity[r, t] = (
        gp.Sum(window[i, t2].where[(time[t2] <= time[t]) & (time[t] < time[t2] + duration[i])], use[i, r] * x[i, t2])
        <= CAPACITY
    )
    project_end = gp.Equation(m, "project_end", domain=i)
    project_end[i] = gp.Sum(window[i, t], time[t] * x[i, t]) + duration[i] <= end

    model = gp.Model(m, "rcpsp", equations=m.getEquations(), problem="MIP", sense="min", objective=end)
    model.solve(options=gp.Options(relative_optimality_gap=0, threads=4, time_limit=600))
    assert model.status == gp.ModelStatus.OptimalGlobal, model.status
    start = {a: int(b[1:]) for (a, b), v in x.toDict().items() if v > 0.5}
    return {"objective": round(model.objective_value), "start": start}


if __name__ == "__main__":
    print(solve())
