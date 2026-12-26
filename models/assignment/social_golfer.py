"""Social golfer problem with 15 golfers, five flights and seven days (Social golfer.ipynb).

Every golfer plays every day in a flight of three, and no two golfers meet more than once. The notebook assigns golfers
to numbered flights and links pairs of golfers. Here one of the 455 possible groups of three is selected per flight,
which removes the symmetry of the flight numbers; the groups of the first day are fixed.
"""

from itertools import combinations

import gamspy as gp

GOLFERS, DAYS = 15, 7


def solve():
    groups = {"-".join(map(str, g)): g for g in combinations(range(1, GOLFERS + 1), 3)}
    m = gp.Container()
    i = gp.Set(m, "i", records=range(1, GOLFERS + 1), description="golfers")
    j = gp.Alias(m, "j", i)
    d = gp.Set(m, "d", records=[f"day{k + 1}" for k in range(DAYS)])
    g = gp.Set(m, "g", records=list(groups), description="possible groups")
    member = gp.Set(m, "member", domain=[g, i], records=[(name, k) for name, group in groups.items() for k in group])
    first = gp.Set(m, "first", domain=g, records=["1-2-3", "4-5-6", "7-8-9", "10-11-12", "13-14-15"])
    play = gp.Variable(m, "play", type="binary", domain=[g, d], description="group plays on the day")
    play.fx[first, "day1"] = 1

    daily = gp.Equation(m, "daily", domain=[i, d])
    daily[i, d] = gp.Sum(member[g, i], play[g, d]) == 1
    once = gp.Equation(m, "once", domain=[i, i])
    once[i, j].where[gp.Ord(i) < gp.Ord(j)] = gp.Sum([g, d], play[g, d].where[member[g, i] & member[g, j]]) <= 1

    model = gp.Model(m, "golf", equations=m.getEquations(), problem="MIP", sense=gp.Sense.FEASIBILITY)
    model.solve(options=gp.Options(threads=4, time_limit=600))
    feasible = model.status in (gp.ModelStatus.OptimalGlobal, gp.ModelStatus.Integer)
    assert feasible, model.status
    plan = {}
    for (group, day), v in play.toDict().items():
        if v > 0.5:
            plan.setdefault(day, []).append(groups[group])
    met = [pair for day in plan.values() for group in day for pair in combinations(group, 2)]
    assert len(met) == len(set(met)) == 105
    return {"feasible": feasible, "days": len(plan), "plan": plan}


if __name__ == "__main__":
    print(solve())
