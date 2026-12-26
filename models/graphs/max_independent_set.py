"""All maximum independent sets of the Pappus graph (April Fools day max independent set.ipynb).

After every solve the set found is excluded, until the size of the set drops.
"""

import gamspy as gp
from _graphs import pappus_graph


def solve():
    m = gp.Container()
    i = gp.Set(m, "i", records=range(1, 19), description="nodes")
    j = gp.Alias(m, "j", i)
    c = gp.Set(m, "c", records=[f"cut{k}" for k in range(1, 50)], description="solutions already found")
    edge = gp.Set(m, "edge", domain=[i, i], records=pappus_graph())
    found = gp.Parameter(m, "found", domain=[c, i], description="1 if the node is in the solution")
    active = gp.Set(m, "active", domain=c)
    x = gp.Variable(m, "x", type="binary", domain=i, description="node is in the set")
    independent = gp.Equation(m, "independent", domain=[i, i])
    independent[edge[i, j]] = x[i] + x[j] <= 1
    different = gp.Equation(m, "different", domain=c)
    different[active[c]] = gp.Sum(i, found[c, i] * (1 - x[i]) + (1 - found[c, i]) * x[i]) >= 1
    model = gp.Model(
        m, "independent_set", equations=m.getEquations(), problem="MIP", sense="max", objective=gp.Sum(i, x[i])
    )

    sizes, sets = [], []
    for cut in c.toList():
        model.solve(options=gp.Options(relative_optimality_gap=0))
        assert model.status == gp.ModelStatus.OptimalGlobal
        sizes.append(round(model.objective_value))
        if sizes[-1] < sizes[0]:
            break
        sets.append([int(n) for n, v in x.toDict().items() if v > 0.5])
        found[cut, i] = gp.math.Round(x.l[i])
        active[cut] = True
    return {"objective": sizes[0], "count": len(sets), "next_size": sizes[-1], "sets": sorted(sets)}


if __name__ == "__main__":
    print(solve())
