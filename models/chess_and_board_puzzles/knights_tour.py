"""Longest closed knight's tour whose moves do not cross (Knight tour MILP.ipynb).

Visited cells earn 100 times a random weight, moves have small random costs; one instance is stored in
data/knights_tour.json. Upstream solves the 8 x 8 board on NEOS; the board here is 6 x 6.
"""

import json
from fractions import Fraction
from pathlib import Path

import gamspy as gp

DATA = Path(__file__).resolve().parents[2] / "data" / "knights_tour.json"


def cross(p, q, a, b):
    """True if the segments p-q and a-b have a common point and are not parallel."""
    m1 = Fraction(p[1] - q[1], p[0] - q[0])
    m2 = Fraction(a[1] - b[1], a[0] - b[0])
    if m1 == m2:
        return False
    x = (a[1] - p[1] + m1 * p[0] - m2 * a[0]) / (m1 - m2)
    y = p[1] + m1 * (x - p[0])
    return all(
        min(s[0], t[0]) <= x <= max(s[0], t[0]) and min(s[1], t[1]) <= y <= max(s[1], t[1]) for s, t in ((p, q), (a, b))
    )


def solve():
    data = json.loads(DATA.read_text())
    size = data["size"]
    place = {size * a + b + 1: (a, b) for a in range(size) for b in range(size)}
    moves = {(i, j) for i, p in place.items() for j, q in place.items() if (p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2 == 5}
    pairs = [move for move in moves if move[0] < move[1]]
    crossings = [
        (*u, *v) for u in pairs for v in pairs if u < v and not {*u} & {*v} and cross(*(place[k] for k in (*u, *v)))
    ]

    m = gp.Container()
    i = gp.Set(m, "i", records=list(place), description="cells")
    j, a, b = gp.Alias(m, "j", i), gp.Alias(m, "a", i), gp.Alias(m, "b", i)
    move = gp.Set(m, "move", domain=[i, j], records=sorted(moves), description="knight moves")
    crossing = gp.Set(m, "crossing", domain=[i, j, a, b], records=crossings, description="moves that cross")
    weight = gp.Parameter(m, "weight", domain=i, records=list(enumerate(data["weight"], 1)))
    cost = gp.Parameter(m, "cost", domain=[i, j], records=data["cost"])

    x = gp.Variable(m, "x", "binary", [i, j])
    visit = gp.Variable(m, "visit", "binary", i)
    flow = gp.Variable(m, "flow", "positive", [i, j])
    source = gp.Variable(m, "source", "positive", i)
    flow.up[i, j] = 1
    source.up[i] = gp.Number(1).where[i.sameAs("1")]

    balance = gp.Equation(m, "balance", domain=i)
    balance[i] = source[i] - 0.001 * visit[i] == gp.Sum(move[i, j], flow[i, j] - flow[j, i])
    limit = gp.Equation(m, "limit", domain=[i, j])
    limit[move[i, j]] = flow[i, j] <= x[i, j]
    leave = gp.Equation(m, "leave", domain=i)
    leave[i] = gp.Sum(move[i, j], x[i, j]) == visit[i]
    enter = gp.Equation(m, "enter", domain=i)
    enter[i] = gp.Sum(move[j, i], x[j, i]) == visit[i]
    no_return = gp.Equation(m, "no_return", domain=[i, j])
    no_return[move[i, j]].where[i.val < j.val] = x[i, j] + x[j, i] <= 1
    no_cross = gp.Equation(m, "no_cross", domain=[i, j, a, b], description="one row for the directions of both moves")
    no_cross[crossing[i, j, a, b]] = x[i, j] + x[j, i] + x[a, b] + x[b, a] <= 1

    tour = gp.Model(
        m,
        "tour",
        equations=m.getEquations(),
        problem="MIP",
        sense=gp.Sense.MIN,
        objective=gp.Sum(move, cost[move] * x[move]) - 100 * gp.Sum(i, weight[i] * visit[i]),
    )
    tour.solve(options=gp.Options(relative_optimality_gap=0, threads=4))
    assert tour.status == gp.ModelStatus.OptimalGlobal
    return {"objective": tour.objective_value, "cells": round(sum(visit.toDict().values()))}


if __name__ == "__main__":
    print(solve())
