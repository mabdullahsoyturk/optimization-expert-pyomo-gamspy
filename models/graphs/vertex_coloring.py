"""Coloring the nodes of a graph with few colors (vertexcoloring.ipynb)."""

import gamspy as gp
from _graphs import turan_graph


def solve():
    m = gp.Container()
    i = gp.Set(m, "i", records=range(1, 9), description="nodes")
    j = gp.Alias(m, "j", i)
    c = gp.Set(m, "c", records=[f"c{k}" for k in range(1, 6)], description="colors")
    edge = gp.Set(m, "edge", domain=[i, i], records=turan_graph())
    x = gp.Variable(m, "x", type="binary", domain=[i, c], description="node has the color")
    used = gp.Variable(m, "used", type="positive", domain=c, description="color is used")
    used.up[c] = 1

    one = gp.Equation(m, "one", domain=i)
    one[i] = gp.Sum(c, x[i, c]) == 1
    different = gp.Equation(m, "different", domain=[i, i, c])
    different[edge[i, j], c] = x[i, c] + x[j, c] <= 1
    use = gp.Equation(m, "use", domain=[i, c])
    use[i, c] = x[i, c] <= used[c]
    order = gp.Equation(m, "order", domain=c)
    order[c].where[gp.Ord(c) < gp.Card(c)] = used[c.lead(1)] <= used[c]
    model = gp.Model(
        m, "vertices", equations=m.getEquations(), problem="MIP", sense="min", objective=gp.Sum(c, used[c])
    )
    model.solve(options=gp.Options(relative_optimality_gap=0))
    assert model.status == gp.ModelStatus.OptimalGlobal
    return {
        "objective": round(model.objective_value, 6),
        "color": {int(a): b for (a, b), v in x.toDict().items() if v > 0.5},
    }


if __name__ == "__main__":
    print(solve())
