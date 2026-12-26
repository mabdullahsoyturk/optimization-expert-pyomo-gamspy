"""Projectiles that are launched at different times and arrive together at given points (projectile- GitHub-V2.ipynb).

The common arrival time is minimized. The notebook uses the 3377 dark pixels of a logo as targets. Its own random
instance with ten targets, which it overwrites, is used here. The arrival time is at its lower bound, so the local
solution of the NLP is a global one.
"""

import json
from math import cos, pi, sin
from pathlib import Path

import gamspy as gp

DATA = Path(__file__).resolve().parents[2] / "data" / "machine_learning" / "projectile.json"


def solve():
    data = json.loads(DATA.read_text())
    m = gp.Container()
    i = gp.Set(m, "i", records=[f"p{k + 1}" for k in range(len(data["x"]))], description="projectiles")

    def column(values):
        return [(f"p{k + 1}", v) for k, v in enumerate(values)]

    # the notebook shifts the targets by the smallest coordinate
    x = gp.Parameter(m, "x", domain=i, records=column(v + min(data["x"]) for v in data["x"]))
    y = gp.Parameter(m, "y", domain=i, records=column(v + min(data["y"]) for v in data["y"]))
    launch = gp.Parameter(m, "launch", domain=i, records=column(data["launch"]))
    speed = gp.Variable(m, "speed", domain=i)
    speed.lo[i], speed.up[i] = 1, 100
    angle = gp.Variable(m, "angle", domain=i)
    angle.lo[i], angle.up[i] = 0, pi / 2
    t = gp.Variable(m, "t", description="arrival time")
    t.lo[...], t.up[...] = 10, 30
    speed.l[i], angle.l[i], t.l[...] = 50, 1, 15

    horizontal = gp.Equation(m, "horizontal", domain=i)
    horizontal[i] = x[i] == speed[i] * gp.math.cos(angle[i]) * (t - launch[i])
    vertical = gp.Equation(m, "vertical", domain=i)
    vertical[i] = y[i] == speed[i] * gp.math.sin(angle[i]) * (t - launch[i]) - 5 * gp.math.sqr(t - launch[i])
    model = gp.Model(m, "projectiles", equations=m.getEquations(), problem="NLP", sense="min", objective=t)
    model.solve()
    assert model.status in (gp.ModelStatus.OptimalGlobal, gp.ModelStatus.OptimalLocal), model.status
    v, a = speed.toDict(), angle.toDict()
    return {
        "objective": model.objective_value,
        "horizontal_speed": [v[k] * cos(a[k]) for k in v],
        "vertical_speed": [v[k] * sin(a[k]) for k in v],
    }


if __name__ == "__main__":
    print(solve())
