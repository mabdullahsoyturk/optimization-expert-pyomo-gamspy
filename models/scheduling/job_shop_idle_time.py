"""Permutation flow shop with makespan and machine idle time (JobShop_CP_ORTools_Idle_time.ipynb).

Every job visits the machines in the same order and all machines process the jobs in the same sequence. The first solve
minimizes the makespan, the second one adds 100 times the time between the first start and the last end on every
machine. The no-overlap constraints of CP-SAT follow from the common sequence, which is modelled with big-M constraints.
"""

import gamspy as gp

DURATION = {
    "R1": [1, 3, 6, 7, 3, 6],
    "R2": [8, 5, 10, 10, 10, 4],
    "R3": [5, 4, 8, 9, 1, 7],
    "R4": [5, 5, 5, 3, 8, 9],
    "R5": [9, 3, 5, 4, 3, 1],
    "R6": [3, 3, 9, 10, 4, 1],
}
HORIZON = 100


def solve():
    m = gp.Container()
    r = gp.Set(m, "r", records=list(DURATION), description="machines")
    j = gp.Set(m, "j", records=[f"J{k + 1}" for k in range(6)], description="jobs")
    j2 = gp.Alias(m, "j2", j)
    duration = gp.Parameter(
        m,
        "duration",
        domain=[j, r],
        records=[(f"J{k + 1}", q, d) for q, row in DURATION.items() for k, d in enumerate(row)],
    )
    weight_span = gp.Parameter(m, "weight_span")
    weight_idle = gp.Parameter(m, "weight_idle")

    start = gp.Variable(m, "start", type="positive", domain=[j, r])
    start.up[j, r] = HORIZON
    first = gp.Variable(m, "first", type="binary", domain=[j, j], description="j is processed before j2")
    span = gp.Variable(m, "span", type="positive")
    begin = gp.Variable(m, "begin", type="positive", domain=r, description="first start on the machine")
    end = gp.Variable(m, "end", type="positive", domain=r, description="last end on the machine")

    one_order = gp.Equation(m, "one_order", domain=[j, j])
    one_order[j, j2].where[gp.Ord(j) > gp.Ord(j2)] = first[j, j2] + first[j2, j] == 1
    sequence = gp.Equation(m, "sequence", domain=[j, j, r])
    sequence[j, j2, r].where[~j.sameAs(j2)] = start[j, r] + duration[j, r] <= (
        start[j2, r] + HORIZON * (1 - first[j, j2])
    )
    route = gp.Equation(m, "route", domain=[j, r])
    route[j, r].where[gp.Ord(r) > 1] = start[j, r.lag(1)] + duration[j, r.lag(1)] <= start[j, r]
    makespan = gp.Equation(m, "makespan", domain=[j, r])
    makespan[j, r] = start[j, r] + duration[j, r] <= span
    define_begin = gp.Equation(m, "define_begin", domain=[j, r])
    define_begin[j, r] = begin[r] <= start[j, r]
    define_end = gp.Equation(m, "define_end", domain=[j, r])
    define_end[j, r] = end[r] >= start[j, r] + duration[j, r]

    model = gp.Model(
        m,
        "flow_shop",
        equations=m.getEquations(),
        problem="MIP",
        sense="min",
        objective=weight_span * span + weight_idle * gp.Sum(r, end[r] - begin[r]),
    )

    def run(w1, w2):
        weight_span[...], weight_idle[...] = w1, w2
        model.solve(options=gp.Options(relative_optimality_gap=0, threads=4))
        assert model.status == gp.ModelStatus.OptimalGlobal
        return round(model.objective_value, 6), start.toDict()

    makespan_value, schedule = run(1, 0)
    objective_idle, schedule_idle = run(1, 100)
    return {
        "makespan": makespan_value,
        "objective_idle": objective_idle,
        "start": schedule,
        "start_idle": schedule_idle,
    }


if __name__ == "__main__":
    print(solve())
