"""Multi-mode resource-constrained project scheduling (mrcpsp.ipynb)."""

import gamspy as gp

DURATION = [(0, 0), (3, 4), (2, 4), (2, 3), (2, 2), (3, 3), (4, 6), (0, 0)]  # per activity in mode 1 and 2
USE = {  # activity: use of R1 and R2 in mode 1, in mode 2
    1: ((2, 5), (1, 1)),
    2: ((3, 6), (3, 2)),
    3: ((4, 2), (2, 2)),
    4: ((3, 6), (4, 4)),
    5: ((3, 1), (1, 7)),
    6: ((2, 1), (1, 1)),
}
CAPACITY = {"R1": 3, "R2": 15}
PRECEDENCE = [(0, 1), (0, 2), (1, 3), (3, 5), (2, 4), (4, 6), (5, 7), (6, 7)]
PERIODS = 20


def solve():
    m = gp.Container()
    t = gp.Set(m, "t", records=[f"t{k}" for k in range(PERIODS)], description="points in time")
    i = gp.Set(m, "i", records=[f"a{k}" for k in range(len(DURATION))], description="activities")
    k = gp.Set(m, "k", records=["mode1", "mode2"], description="modes")
    r = gp.Set(m, "r", records=list(CAPACITY), description="resources")
    i2, t2 = gp.Alias(m, "i2", i), gp.Alias(m, "t2", t)
    before = gp.Set(m, "before", domain=[i, i], records=[(f"a{a}", f"a{b}") for a, b in PRECEDENCE])
    duration = gp.Parameter(
        m,
        "duration",
        domain=[i, k],
        records=[(f"a{a}", f"mode{q + 1}", d[q]) for a, d in enumerate(DURATION) for q in (0, 1)],
    )
    use = gp.Parameter(
        m,
        "use",
        domain=[i, k, r],
        records=[
            (f"a{a}", f"mode{q + 1}", f"R{s + 1}", u[q][s]) for a, u in USE.items() for q in (0, 1) for s in (0, 1)
        ],
    )
    capacity = gp.Parameter(m, "capacity", domain=r, records=list(CAPACITY.items()))
    time = gp.Parameter(m, "time", domain=t)
    time[t] = gp.Ord(t) - 1
    can_start = gp.Set(m, "can_start", domain=[i, k, t], description="start times that end within the horizon")
    can_start[i, k, t] = time[t] + duration[i, k] <= PERIODS - 1

    x = gp.Variable(m, "x", type="binary", domain=[i, k, t], description="activity starts at t in mode k")
    span = gp.Variable(m, "span", type="positive", description="makespan")
    end = gp.Sum(can_start[i, k, t], (time[t] + duration[i, k]) * x[i, k, t])

    once = gp.Equation(m, "once", domain=i)
    once[i] = gp.Sum(can_start[i, k, t], x[i, k, t]) == 1
    precedence = gp.Equation(m, "precedence", domain=[i, i])
    precedence[before[i, i2]] = end <= gp.Sum(can_start[i2, k, t], time[t] * x[i2, k, t])
    resource = gp.Equation(m, "resource", domain=[r, t])
    resource[r, t] = (
        gp.Sum(
            can_start[i, k, t2].where[(time[t2] <= time[t]) & (time[t] < time[t2] + duration[i, k])],
            use[i, k, r] * x[i, k, t2],
        )
        <= capacity[r]
    )
    makespan = gp.Equation(m, "makespan", domain=i)
    makespan[i] = end <= span

    model = gp.Model(m, "mrcpsp", equations=m.getEquations(), problem="MIP", sense="min", objective=span)
    model.solve(options=gp.Options(relative_optimality_gap=0, threads=4))
    assert model.status == gp.ModelStatus.OptimalGlobal
    plan = {a: (mode, int(b[1:])) for (a, mode, b), v in x.toDict().items() if v > 0.5}
    return {"objective": round(model.objective_value, 6), "plan": plan}


if __name__ == "__main__":
    print(solve())
