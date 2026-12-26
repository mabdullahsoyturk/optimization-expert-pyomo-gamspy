"""Connected hours of a clock whose numbers add up to 39 (Clock_CP.ipynb).

Upstream looks for one set of hours. Several exist, so this version cuts off each set found and solves again until
none is left.
"""

import gamspy as gp


def solve(total=39):
    m = gp.Container()
    n = gp.Set(m, "n", records=range(1, 13), description="hours")
    i = gp.Alias(m, "i", n)
    s = gp.Set(m, "s", records=[f"s{k}" for k in range(1, 51)], description="solutions")
    near = gp.Set(m, "near", domain=[n, i], description="neighbours on the dial")
    near[n, i] = (gp.math.abs(n.val - i.val) == 1) | (gp.math.abs(n.val - i.val) == 11)
    found = gp.Set(m, "found", domain=s)
    old = gp.Parameter(m, "old", domain=[s, n], description="hours used by solution s")

    use = gp.Variable(m, "use", "binary", n)
    select = gp.Variable(m, "select", "binary", n, description="hour that feeds the connectivity flow")
    source = gp.Variable(m, "source", "positive", n)
    flow = gp.Variable(m, "flow", "positive", [n, i])

    balance = gp.Equation(m, "balance", domain=n)
    balance[n] = gp.Sum(near[n, i], flow[n, i] - flow[i, n]) == source[n] - use[n]
    leave = gp.Equation(m, "leave", domain=[n, i])
    leave[near[n, i]] = flow[n, i] <= 20 * use[n]
    enter = gp.Equation(m, "enter", domain=[n, i])
    enter[near[n, i]] = flow[n, i] <= 20 * use[i]
    source_limit = gp.Equation(m, "source_limit", domain=n)
    source_limit[n] = source[n] <= 20 * select[n]
    source_used = gp.Equation(m, "source_used", domain=n)
    source_used[n] = select[n] <= use[n]
    one_source = gp.Equation(m, "one_source")
    one_source[...] = gp.Sum(n, select[n]) == 1
    target = gp.Equation(m, "target")
    target[...] = gp.Sum(n, n.val * use[n]) == total
    cut = gp.Equation(m, "cut", domain=s)
    cut[s] = gp.Sum(n, old[s, n] * (1 - use[n]) + (1 - old[s, n]) * use[n]) >= gp.Number(1).where[found[s]]

    clock = gp.Model(m, "clock", equations=m.getEquations(), problem="MIP", sense=gp.Sense.FEASIBILITY)
    sets = []
    for label in s.toList():
        clock.solve()
        if clock.status in (gp.ModelStatus.IntegerInfeasible, gp.ModelStatus.InfeasibleGlobal):
            break
        assert clock.status == gp.ModelStatus.OptimalGlobal
        hours = [int(k) for k, level in use.toDict().items() if level > 0.5]
        sets.append(hours)
        old[label, n] = gp.math.Round(use.l[n])
        found[label] = True
    else:
        raise RuntimeError("more solutions than expected")
    return {"solutions": len(sets), "hours": sorted(sets)}


if __name__ == "__main__":
    print(solve())
