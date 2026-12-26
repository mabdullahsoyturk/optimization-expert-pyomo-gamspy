"""Shortest walk through all stations of a metro network (Metro map -V3-github.ipynb).

The walk starts at station 30 and may use lines and stations several times. Step k costs k, so a walk with T steps costs
T*(T + 1)/2. The notebook multiplies every cost with a random factor between 1 and 1.01, which is left out here, and
stops at a gap of 4 percent.

The notebook has a binary variable per link and step. Here the variables count how often every link is used in each
direction. Such numbers belong to a walk if they are balanced at all stations except the two ends and connect all
stations, which is ensured by a unit flow from the start to every station. The walk is then put together from the links.
"""

import gamspy as gp

LINES = [range(1, 21), range(22, 31), range(31, 37), range(37, 41), range(41, 47)]
LINKS = [(11, 22), (11, 21), (11, 40), (11, 31), (9, 46), (9, 47), (47, 48), (33, 48)]
STATIONS, MAX_STEPS, START = 48, 90, "30"


def build_walk(uses):
    """Walk from the start that uses every link as often as given (Hierholzer's algorithm)."""
    leaving = {}
    for (a, b), count in uses.items():
        leaving.setdefault(a, []).extend([b] * round(count))
    stack, walk = [START], []
    while stack:
        if leaving.get(stack[-1]):
            stack.append(leaving[stack[-1]].pop())
        else:
            walk.append(stack.pop())
    return walk[::-1]


def solve():
    links = LINKS + [pair for line in LINES for pair in zip(line, line[1:])]
    m = gp.Container()
    i = gp.Set(m, "i", records=range(1, STATIONS + 1), description="stations")
    j, t = gp.Alias(m, "j", i), gp.Alias(m, "t", i)
    arc = gp.Set(m, "arc", domain=[i, i], records=links + [(b, a) for a, b in links])

    use = gp.Variable(m, "use", type="integer", domain=[i, i], description="how often the walk goes from i to j")
    use.up[i, j] = MAX_STEPS
    end = gp.Variable(m, "end", type="binary", domain=i, description="last station of the walk")
    flow = gp.Variable(
        m, "flow", type="positive", domain=[i, i, i], description="unit flow from the start to station t"
    )

    one_end = gp.Equation(m, "one_end")
    one_end[...] = gp.Sum(i, end[i]) == 1
    balance = gp.Equation(m, "balance", domain=i)
    balance[i] = gp.Sum(arc[i, j], use[i, j]) - gp.Sum(arc[j, i], use[j, i]) == (
        gp.Number(1).where[i.sameAs(START)] - end[i]
    )
    reach = gp.Equation(m, "reach", domain=[i, i])
    reach[i, t].where[~t.sameAs(START)] = gp.Sum(arc[j, i], flow[j, i, t]) - gp.Sum(arc[i, j], flow[i, j, t]) == (
        gp.Number(1).where[i.sameAs(t)] - gp.Number(1).where[i.sameAs(START)]
    )
    on_walk = gp.Equation(m, "on_walk", domain=[i, i, i])
    on_walk[arc[i, j], t] = flow[i, j, t] <= use[i, j]
    steps = gp.Sum(arc[i, j], use[i, j])
    min_steps = gp.Equation(m, "min_steps")
    min_steps[...] = steps >= STATIONS
    max_steps = gp.Equation(m, "max_steps")
    max_steps[...] = steps <= MAX_STEPS

    model = gp.Model(m, "metro", equations=m.getEquations(), problem="MIP", sense="min", objective=steps)
    model.solve(options=gp.Options(relative_optimality_gap=0))
    assert model.status == gp.ModelStatus.OptimalGlobal, model.status
    count = round(model.objective_value)
    walk = build_walk({k: v for k, v in use.toDict().items() if v > 0.5})
    assert len(walk) == count + 1 and len(set(walk)) == STATIONS
    return {"objective": count * (count + 1) // 2, "steps": count, "walk": walk}


if __name__ == "__main__":
    print(solve())
