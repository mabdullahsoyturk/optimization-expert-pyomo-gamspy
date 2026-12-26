"""Assignment of 50 projects to 10 periods with precedence constraints, shared by the two project notebooks."""

import gamspy as gp

BEFORE = [  # the first project is not later than the second one
    (7, 1), (8, 1), (7, 2), (7, 3), (7, 4), (15, 6), (13, 8), (15, 8), (18, 9), (19, 9), (20, 9), (16, 10), (17, 10),
    (19, 12), (19, 14), (21, 16), (22, 16), (24, 16), (21, 17), (25, 17), (26, 17), (28, 17), (23, 18), (26, 18),
    (27, 19), (28, 19), (25, 20), (27, 20), (32, 21), (29, 22), (30, 22), (32, 22), (29, 23), (32, 23), (29, 24),
    (30, 24), (31, 24), (29, 25), (32, 25), (31, 26), (29, 27), (30, 27), (31, 27), (30, 28), (32, 28), (33, 29),
    (34, 29), (35, 29), (33, 31), (36, 31), (37, 31), (36, 32), (41, 33), (44, 33), (45, 33), (39, 34), (40, 35),
    (39, 36), (42, 37), (44, 37), (45, 37), (40, 38), (41, 38), (43, 38), (44, 38), (47, 39), (46, 41), (47, 41),
    (47, 42), (49, 47),
]  # fmt: skip
LOAD = [
    3, 7, 6, 1, 3, 2, 5, 1, 7, 10, 4, 9, 9, 10, 6, 8, 4, 1, 10, 9, 8, 5, 10, 5, 9,
    4, 1, 3, 3, 3, 2, 8, 9, 9, 8, 4, 10, 2, 4, 8, 1, 7, 7, 1, 8, 2, 10, 4, 4, 9,
]  # fmt: skip
PERIODS = 10
MIN_LOAD, MAX_LOAD = 2, 100
MIN_COUNT, MAX_COUNT = 2, 10


class ProjectSchedule:
    def __init__(self):
        self.m = m = gp.Container()
        i = gp.Set(m, "i", records=range(1, len(LOAD) + 1), description="projects")
        t = gp.Set(m, "t", records=[f"t{k}" for k in range(1, PERIODS + 1)], description="periods")
        i2 = gp.Alias(m, "i2", i)
        before = gp.Set(m, "before", domain=[i, i], records=BEFORE)
        load = gp.Parameter(m, "load", domain=i, records=[(k + 1, v) for k, v in enumerate(LOAD)])

        self.assign = assign = gp.Variable(
            m, "assign", type="binary", domain=[i, t], description="project is in period t"
        )
        self.max_load = gp.Variable(m, "max_load", type="positive", description="largest load of a period")
        self.max_load.up[...] = 100

        order = gp.Equation(m, "order", domain=[i, i])
        order[before[i, i2]] = gp.Sum(t, gp.Ord(t) * assign[i, t]) <= gp.Sum(t, gp.Ord(t) * assign[i2, t])
        once = gp.Equation(m, "once", domain=i)
        once[i] = gp.Sum(t, assign[i, t]) == 1
        count_low = gp.Equation(m, "count_low", domain=t)
        count_low[t] = gp.Sum(i, assign[i, t]) >= MIN_COUNT
        count_high = gp.Equation(m, "count_high", domain=t)
        count_high[t] = gp.Sum(i, assign[i, t]) <= MAX_COUNT
        load_low = gp.Equation(m, "load_low", domain=t)
        load_low[t] = gp.Sum(i, load[i] * assign[i, t]) >= MIN_LOAD
        load_high = gp.Equation(m, "load_high", domain=t)
        load_high[t] = gp.Sum(i, load[i] * assign[i, t]) <= MAX_LOAD
        largest = gp.Equation(m, "largest", domain=t)
        largest[t] = gp.Sum(i, load[i] * assign[i, t]) <= self.max_load
        self.weighted_time = gp.Sum([i, t], gp.Ord(t) * load[i] * assign[i, t])

    def minimize(self, name, objective):
        model = gp.Model(self.m, name, equations=self.m.getEquations(), problem="MIP", sense="min", objective=objective)
        model.solve(options=gp.Options(relative_optimality_gap=0, threads=4, time_limit=300))
        assert model.status == gp.ModelStatus.OptimalGlobal, model.status
        return round(model.objective_value, 6)

    def plan(self):
        return {i: t for (i, t), v in self.assign.toDict().items() if v > 0.5}
