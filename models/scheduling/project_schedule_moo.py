"""Pareto front between the largest load and the weighted time of a project schedule (Project-Class-module-github-
MOO.ipynb).

The largest load is minimized for 21 limits on the weighted time. The largest limit is the weighted time that the
notebook found when it minimized the load only; that solution is not unique, so its printed value is used.
"""

import gamspy as gp
from _projects import ProjectSchedule

POINTS, LARGEST_WEIGHTED_TIME = 20, 1543


def solve():
    schedule = ProjectSchedule()
    smallest_load = schedule.minimize("level", schedule.max_load)
    earliest = schedule.minimize("early", schedule.weighted_time)

    limit = gp.Parameter(schedule.m, "limit")
    time_limit = gp.Equation(schedule.m, "time_limit")
    time_limit[...] = schedule.weighted_time <= limit
    limits = [(LARGEST_WEIGHTED_TIME - earliest) * k / POINTS + earliest for k in range(POINTS + 1)]
    front = []
    for value in limits:
        limit[...] = value
        front.append(schedule.minimize("epsilon", schedule.max_load))
    return {"min_maxload": smallest_load, "min_weighted_time": earliest, "limits": limits, "front": front}


if __name__ == "__main__":
    print(solve())
