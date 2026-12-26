"""Coloring the edges of a graph with few colors (Edgecoloring.ipynb)."""

import gamspy as gp
from _graphs import turan_graph


def solve():
    edges = {f"{a}-{b}": (a, b) for a, b in turan_graph()}
    m = gp.Container()
    e = gp.Set(m, "e", records=list(edges), description="edges")
    f = gp.Alias(m, "f", e)
    c = gp.Set(m, "c", records=[f"c{k}" for k in range(1, 11)], description="colors")
    touch = gp.Set(
        m,
        "touch",
        domain=[e, e],
        records=[(a, b) for a in edges for b in edges if a < b and set(edges[a]) & set(edges[b])],
        description="edges with a common node",
    )
    x = gp.Variable(m, "x", type="binary", domain=[e, c], description="edge has the color")
    used = gp.Variable(m, "used", type="positive", domain=c, description="color is used")
    used.up[c] = 1

    one = gp.Equation(m, "one", domain=e)
    one[e] = gp.Sum(c, x[e, c]) == 1
    different = gp.Equation(m, "different", domain=[e, e, c])
    different[touch[e, f], c] = x[e, c] + x[f, c] <= 1
    use = gp.Equation(m, "use", domain=[e, c])
    use[e, c] = x[e, c] <= used[c]
    order = gp.Equation(m, "order", domain=c)
    order[c].where[gp.Ord(c) < gp.Card(c)] = used[c.lead(1)] <= used[c]
    model = gp.Model(m, "edges", equations=m.getEquations(), problem="MIP", sense="min", objective=gp.Sum(c, used[c]))
    model.solve(options=gp.Options(relative_optimality_gap=0, threads=4, time_limit=600))
    assert model.status == gp.ModelStatus.OptimalGlobal, model.status
    return {
        "objective": round(model.objective_value, 6),
        "color": {a: b for (a, b), v in x.toDict().items() if v > 0.5},
    }


if __name__ == "__main__":
    print(solve())
