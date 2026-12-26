"""Empty one of three buckets by doubling the contents of another (Empty-Bucket-Github.ipynb)."""

import gamspy as gp

CONTENTS = [3, 4, 8]


def solve():
    total = sum(CONTENTS)
    m = gp.Container()
    t = gp.Set(m, "t", records=range(1, 9), description="steps")
    i = gp.Set(m, "i", records=["b1", "b2", "b3"], description="buckets")
    j = gp.Alias(m, "j", i)
    start = gp.Parameter(m, "start", domain=i, records=list(zip(["b1", "b2", "b3"], CONTENTS)))
    other = gp.Set(m, "other", domain=[i, j])
    other[i, j] = ~i.sameAs(j)

    pour = gp.Variable(m, "pour", "binary", [i, j, t], description="pour from i to j in step t")
    move = gp.Variable(m, "move", "positive", [i, j, t], description="amount poured")
    v = gp.Variable(m, "v", "positive", [i, t], description="contents")
    empty = gp.Variable(m, "empty", "binary", [i, t])
    z = gp.Variable(m, "z", "positive", t, description="step t is needed")
    move.up[i, j, t] = total / 2
    v.up[i, t] = total
    z.up[t] = 1

    into = gp.Sum(other[i, j], pour[j, i, t.lag(1)])
    contents = gp.Equation(m, "contents", domain=[i, t])
    contents[i, t] = v[i, t] == start[i].where[t.first] + (
        v[i, t.lag(1)] - gp.Sum(other[i, j], move[i, j, t.lag(1)] - move[j, i, t.lag(1)])
    )
    limit = gp.Equation(m, "limit", domain=[i, j, t])
    limit[other[i, j], t] = move[i, j, t] <= total * pour[i, j, t]
    doubles_low = gp.Equation(m, "doubles_low", domain=[i, t])
    doubles_low[i, t].where[~t.first] = -(v[i, t] - 2 * v[i, t.lag(1)]) <= total * (1 - into)
    doubles_high = gp.Equation(m, "doubles_high", domain=[i, t])
    doubles_high[i, t].where[~t.first] = v[i, t] - 2 * v[i, t.lag(1)] <= total * (1 - into)
    one_pour = gp.Equation(m, "one_pour", domain=t)
    one_pour[t] = gp.Sum(other[i, j], pour[i, j, t]) <= z[t]
    is_empty = gp.Equation(m, "is_empty", domain=[i, t])
    is_empty[i, t] = v[i, t] <= total * (1 - empty[i, t])
    finally_empty = gp.Equation(m, "finally_empty")
    finally_empty[...] = gp.Sum((i, t), empty[i, t]) >= 1
    stop = gp.Equation(m, "stop", domain=[i, t])
    stop[i, t] = z[t] <= 1 - empty[i, t]
    no_restart = gp.Equation(m, "no_restart", domain=t)
    no_restart[t].where[~t.first] = z[t] <= z[t.lag(1)]

    bucket = gp.Model(
        m, "bucket", equations=m.getEquations(), problem="MIP", sense=gp.Sense.MIN, objective=gp.Sum(t, t.val * z[t])
    )
    bucket.solve(options=gp.Options(relative_optimality_gap=0))
    assert bucket.status == gp.ModelStatus.OptimalGlobal
    pours = [(k, a, b) for (a, b, k), level in pour.toDict().items() if level > 0.5]
    return {"objective": bucket.objective_value, "pours": sorted(pours)}


if __name__ == "__main__":
    print(solve())
