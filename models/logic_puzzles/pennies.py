"""Pack 16 pennies into a quarter disk with the largest sum of x coordinates (Pennies.py).

A nonconvex NLP. The upstream run from the default starting point ends at a locally infeasible point, so the model is
solved from many random starting points and the best local optimum is returned.
"""

import gamspy as gp
import numpy as np


def solve(pennies=16, starts=40):
    radius = 19.05 / 2
    border = 7 * radius + 1.35 * radius  # largest distance of a penny centre: 4 * (2 r) + 1.35 r - r
    m = gp.Container()
    i = gp.Set(m, "i", records=range(1, pennies + 1), description="pennies")
    j = gp.Alias(m, "j", i)
    x = gp.Variable(m, "x", domain=i)
    y = gp.Variable(m, "y", domain=i)
    for v in (x, y):
        v.lo[i] = radius
        v.up[i] = border
    inside = gp.Equation(m, "inside", domain=i)
    inside[i] = gp.math.sqr(x[i]) + gp.math.sqr(y[i]) <= border**2
    apart = gp.Equation(m, "apart", domain=[i, j])
    apart[i, j].where[i.val > j.val] = gp.math.sqr(x[i] - x[j]) + gp.math.sqr(y[i] - y[j]) >= (2 * radius) ** 2
    packing = gp.Model(
        m, "packing", equations=[inside, apart], problem="NLP", sense=gp.Sense.MAX, objective=gp.Sum(i, x[i])
    )
    rng = np.random.default_rng(0)
    best, found = -np.inf, 0
    for _ in range(starts):
        for v in (x, y):
            points = rng.uniform(radius, border, pennies)
            start = gp.Parameter(m, f"{v.name}_start", domain=i, records=list(enumerate(points, 1)))
            v.l[i] = start[i]
        packing.solve(solver="ipopt")
        if packing.status in (gp.ModelStatus.OptimalLocal, gp.ModelStatus.OptimalGlobal):
            found += 1
            best = max(best, packing.objective_value)
    assert found > 0
    return {"objective": best, "feasible_starts": found}


if __name__ == "__main__":
    print(solve())
