"""Longest walk of a knight on a board with banned cells (One_Knight_Stansd_.ipynb)."""

import gamspy as gp

BANNED = {1, 2, 7, 5, 6, 12, 15, 16, 19, 25, 26, 29, 30, 24}
START = 13


def solve():
    place = {6 * r + c + 1: (r, c) for r in range(5) for c in range(6)}
    free = [k for k in place if k not in BANNED]
    m = gp.Container()
    i = gp.Set(m, "i", records=free, description="cells that can be used")
    j = gp.Alias(m, "j", i)
    move = gp.Set(
        m,
        "move",
        domain=[i, j],
        records=[(p, q) for p in free for q in free if {abs(place[p][k] - place[q][k]) for k in (0, 1)} == {1, 2}],
    )
    x = gp.Variable(m, "x", "binary", [i, j])
    visit = gp.Variable(m, "visit", "binary", i)
    flow = gp.Variable(m, "flow", "positive", [i, j])
    source = gp.Variable(m, "source", "positive", i)
    flow.up[i, j] = 1
    source.fx[i].where[~i.sameAs(str(START))] = 0

    balance = gp.Equation(m, "balance", domain=i)
    balance[i] = source[i] - visit[i] / 100 == gp.Sum(move[i, j], flow[i, j] - flow[j, i])
    limit = gp.Equation(m, "limit", domain=[i, j])
    limit[move[i, j]] = flow[i, j] <= x[i, j]
    leave = gp.Equation(m, "leave", domain=i)
    leave[i] = gp.Sum(move[i, j], x[i, j]) <= 1
    enter = gp.Equation(m, "enter", domain=i)
    enter[i] = gp.Sum(move[j, i], x[j, i]) <= gp.Number(1).where[~i.sameAs(str(START))]

    walk = gp.Model(
        m, "walk", equations=m.getEquations(), problem="MIP", sense=gp.Sense.MAX, objective=gp.Sum(i, visit[i])
    )
    walk.solve(options=gp.Options(relative_optimality_gap=0))
    assert walk.status == gp.ModelStatus.OptimalGlobal
    return {"objective": walk.objective_value}


if __name__ == "__main__":
    print(solve())
