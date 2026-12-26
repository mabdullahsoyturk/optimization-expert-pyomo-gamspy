"""Job shop with flexible preventive maintenance (maintenance_CP.py, data_maintenance_CP.py).

Every machine needs one maintenance job within a time window, the maintenance crew does one at a time, and the
weighted lateness is minimized. The no-overlap constraints of CP-SAT are written as disjunctions with big-M.
"""

import gamspy as gp

JOBS = {"J1": (96, 2), "J2": (80, 1), "J3": (110, 1), "J4": (72, 3), "J5": (100, 2), "J6": (104, 2)}  # due date, weight
ROUTES = {
    "J1": [("Lathe", 24), ("Drill", 8), ("Furnace", 16), ("Grinder", 16)],
    "J2": [("Lathe", 12), ("Drill", 12), ("Milling", 16)],
    "J3": [("Milling", 20), ("Furnace", 12), ("Drill", 8)],
    "J4": [("Lathe", 20), ("Milling", 8), ("Furnace", 16), ("Grinder", 20)],
    "J5": [("Lathe", 12), ("Drill", 8), ("Milling", 12), ("Grinder", 8)],
    "J6": [("Milling", 24), ("Lathe", 16), ("Drill", 12)],
}
MAINTENANCE = {  # duration, earliest start, latest end
    "Lathe": (8, 24, 48),
    "Milling": (8, 16, 40),
    "Drill": (4, 48, 64),
    "Furnace": (12, 30, 60),
    "Grinder": (6, 60, 84),
}
HORIZON, MAX_LATE = 112, 48


def solve():
    operations = [(job, r, d) for job, route in ROUTES.items() for r, d in route]
    operations += [("Maintenance", r, v[0]) for r, v in MAINTENANCE.items()]
    follows = [(job, a[0], b[0]) for job, route in ROUTES.items() for a, b in zip(route, route[1:])]

    m = gp.Container()
    j = gp.Set(m, "j", records=[*JOBS, "Maintenance"], description="jobs, maintenance included")
    job = gp.Set(m, "job", domain=j, records=list(JOBS))
    r = gp.Set(m, "r", records=list(MAINTENANCE), description="machines")
    j2, r2 = gp.Alias(m, "j2", j), gp.Alias(m, "r2", r)
    op = gp.Set(m, "op", domain=[j, r], records=[o[:2] for o in operations], description="operations")
    follow = gp.Set(m, "follow", domain=[j, r, r], records=follows, description="consecutive operations of a job")
    duration = gp.Parameter(m, "duration", domain=[j, r], records=operations)
    due = gp.Parameter(m, "due", domain=j, records=[(k, v[0]) for k, v in JOBS.items()])
    weight = gp.Parameter(m, "weight", domain=j, records=[(k, v[1]) for k, v in JOBS.items()])

    start = gp.Variable(m, "start", type="positive", domain=[j, r])
    start.up[op[j, r]] = HORIZON - duration[j, r]
    for machine, (length, earliest, latest) in MAINTENANCE.items():
        start.lo["Maintenance", machine] = earliest
        start.up["Maintenance", machine] = latest - length
    late = gp.Variable(m, "late", type="positive", domain=j)
    late.up[job] = MAX_LATE
    before = gp.Variable(m, "before", type="binary", domain=[j, j, r], description="j is before j2 on the machine")
    crew_before = gp.Variable(m, "crew_before", type="binary", domain=[r, r])

    pair = gp.Set(m, "pair", domain=[j, j, r], description="operations that compete for a machine")
    pair[j, j2, r] = op[j, r] & op[j2, r] & (gp.Ord(j) < gp.Ord(j2))
    route = gp.Equation(m, "route", domain=[j, r, r])
    route[follow[j, r, r2]] = start[j, r] + duration[j, r] <= start[j, r2]
    no_overlap_1 = gp.Equation(m, "no_overlap_1", domain=[j, j, r])
    no_overlap_1[pair[j, j2, r]] = start[j, r] + duration[j, r] <= start[j2, r] + HORIZON * (1 - before[j, j2, r])
    no_overlap_2 = gp.Equation(m, "no_overlap_2", domain=[j, j, r])
    no_overlap_2[pair[j, j2, r]] = start[j2, r] + duration[j2, r] <= start[j, r] + HORIZON * before[j, j2, r]
    crew = gp.Equation(m, "crew", domain=[r, r], description="one maintenance job at a time")
    crew[r, r2].where[~r.sameAs(r2)] = start["Maintenance", r] + duration["Maintenance", r] <= (
        start["Maintenance", r2] + HORIZON * (1 - crew_before[r, r2])
    )
    crew_order = gp.Equation(m, "crew_order", domain=[r, r])
    crew_order[r, r2].where[gp.Ord(r) < gp.Ord(r2)] = crew_before[r, r2] + crew_before[r2, r] == 1
    lateness = gp.Equation(m, "lateness", domain=[j, r])
    lateness[op[job[j], r]] = late[j] >= start[j, r] + duration[j, r] - due[j]

    model = gp.Model(
        m,
        "job_shop",
        equations=m.getEquations(),
        problem="MIP",
        sense="min",
        objective=gp.Sum(job, weight[job] * late[job]),
    )
    model.solve(options=gp.Options(relative_optimality_gap=0, threads=4))
    assert model.status == gp.ModelStatus.OptimalGlobal
    return {"objective": round(model.objective_value, 6), "late": late.toDict(), "start": start.toDict()}


if __name__ == "__main__":
    print(solve())
