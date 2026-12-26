"""Scheduling projects as early as possible, weighted with their load (Project-Class-module-github.ipynb)."""

from _projects import ProjectSchedule


def solve():
    schedule = ProjectSchedule()
    return {"objective": schedule.minimize("early", schedule.weighted_time), "plan": schedule.plan()}


if __name__ == "__main__":
    print(solve())
