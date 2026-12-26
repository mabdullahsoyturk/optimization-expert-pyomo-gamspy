"""Assigning movie scenes to shooting days, nine variants (Movie_shooting.ipynb).

Actors are paid for every day on which one of their scenes is shot, and at most five scenes are shot per day.
"""

import gamspy as gp

ACTORS = {  # daily cost, scenes
    "Patt": (26481, [2, 5, 7, 10, 11, 13, 15, 17]),
    "Casta": (25043, [4, 7, 9, 10, 13, 16, 19]),
    "Scolaro": (30310, [3, 6, 9, 10, 14, 16, 17, 18]),
    "Murphy": (4085, [2, 8, 12, 13, 15]),
    "Brown": (7562, [2, 3, 12, 17]),
    "Hacket": (9381, [1, 2, 12, 13, 18]),
    "Anderson": (8770, [5, 6, 14]),
    "McDougal": (5788, [3, 5, 6, 9, 10, 12, 15, 16, 18]),
    "Mercer": (7423, [3, 4, 5, 8, 9, 16]),
    "Spring": (3303, [5, 6]),
    "Thompson": (9593, [6, 9, 12, 15, 18]),
}
SCENES, DAYS, SCENES_PER_DAY = 19, 4, 5


def solve():
    m = gp.Container()
    s = gp.Set(m, "s", records=[f"s{k + 1}" for k in range(SCENES)], description="scenes")
    d = gp.Set(m, "d", records=[f"d{k + 1}" for k in range(DAYS)], description="days")
    a = gp.Set(m, "a", records=list(ACTORS), description="actors")
    plays = gp.Set(m, "plays", domain=[a, s], records=[(k, f"s{q}") for k, v in ACTORS.items() for q in v[1]])
    cost = gp.Parameter(m, "cost", domain=a, records=[(k, v[0]) for k, v in ACTORS.items()])
    absent = gp.Set(m, "absent", domain=[a, d], records=[("Spring", "d1"), ("Spring", "d2"), ("Murphy", "d3")])
    max_actors = gp.Parameter(m, "max_actors")

    shoot = gp.Variable(m, "shoot", type="binary", domain=[s, d], description="scene is shot on the day")
    present = gp.Variable(m, "present", type="binary", domain=[a, d], description="actor is paid for the day")
    day_of_3 = gp.Sum(d, gp.Ord(d) * shoot["s3", d])
    day_of_9 = gp.Sum(d, gp.Ord(d) * shoot["s9", d])

    once = gp.Equation(m, "once", domain=s)
    once[s] = gp.Sum(d, shoot[s, d]) == 1
    per_day = gp.Equation(m, "per_day", domain=d)
    per_day[d] = gp.Sum(s, shoot[s, d]) <= SCENES_PER_DAY
    needed = gp.Equation(m, "needed", domain=[a, s, d])
    needed[plays[a, s], d] = shoot[s, d] <= present[a, d]

    symmetry = gp.Equation(m, "symmetry", domain=d, description="days are sorted by the sum of the scene numbers")
    symmetry[d].where[gp.Ord(d) < gp.Card(d)] = gp.Sum(s, gp.Ord(s) * shoot[s, d]) <= gp.Sum(
        s, gp.Ord(s) * shoot[s, d.lead(1)]
    )
    apart = gp.Equation(m, "apart", domain=d)
    apart[d] = present["Hacket", d] + present["Spring", d] <= 1
    order = gp.Equation(m, "order", description="scene 3 before scene 9")
    order[...] = day_of_3 + 1 <= day_of_9
    consecutive = gp.Equation(m, "consecutive", description="scene 9 on the day after scene 3")
    consecutive[...] = day_of_9 - day_of_3 == 1
    max_scenes = gp.Equation(m, "max_scenes", domain=[a, d], description="at most three scenes per actor and day")
    max_scenes[a, d] = gp.Sum(plays[a, s], shoot[s, d]) <= 3
    actors_per_day = gp.Equation(m, "actors_per_day", domain=d)
    actors_per_day[d] = gp.Sum(a, present[a, d]) <= max_actors
    days_per_actor = gp.Equation(m, "days_per_actor", domain=a)
    days_per_actor[a] = gp.Sum(d, present[a, d]) <= 3
    absence = gp.Equation(m, "absence", domain=[a, d])
    absence[absent[a, d]] = present[a, d] == 0

    variants = {
        "base": [],
        "symmetry_breaking": [symmetry],
        "actors_apart": [apart],
        "scene_order": [order],
        "consecutive_scenes": [consecutive],
        "max_scenes": [max_scenes],
        "max_actors": [actors_per_day],
        "max_days": [actors_per_day, days_per_actor],
        "absences": [actors_per_day, days_per_actor, absence],
    }
    costs, plans = {}, {}
    for name, extra in variants.items():
        max_actors[...] = 7 if name == "max_actors" else 8
        model = gp.Model(
            m,
            f"movie_{name}",
            equations=[once, per_day, needed, *extra],
            problem="MIP",
            sense="min",
            objective=gp.Sum([a, d], cost[a] * present[a, d]),
        )
        model.solve(options=gp.Options(relative_optimality_gap=0, threads=4))
        assert model.status == gp.ModelStatus.OptimalGlobal
        costs[name] = round(model.objective_value)
        plans[name] = {scene: day for (scene, day), v in shoot.toDict().items() if v > 0.5}
    return costs | {"plans": plans}


if __name__ == "__main__":
    print(solve())
