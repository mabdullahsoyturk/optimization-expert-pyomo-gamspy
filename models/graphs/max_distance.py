"""Coloring a graph with the most different colors on neighbouring nodes (max distance.ipynb).

The distance of two colors is measured between their RGB values. The notebook stops with a gap of 10 percent.
"""

from math import dist

import gamspy as gp
from _graphs import turan_graph

COLORS = ["ff7f0e", "2ca02c", "d62728", "9467bd", "8c564b", "e377c2", "7f7f7f", "bcbd22"]


def solve():
    rgb = {c: [int(c[k : k + 2], 16) / 255 for k in (0, 2, 4)] for c in COLORS}
    m = gp.Container()
    i = gp.Set(m, "i", records=range(1, 9), description="nodes")
    j = gp.Alias(m, "j", i)
    c = gp.Set(m, "c", records=COLORS, description="colors")
    c2 = gp.Alias(m, "c2", c)
    edge = gp.Set(m, "edge", domain=[i, i], records=turan_graph())
    w = gp.Parameter(m, "w", domain=[c, c], records=[(a, b, dist(rgb[a], rgb[b])) for a in COLORS for b in COLORS])
    use = gp.Variable(m, "use", type="binary", domain=[i, c], description="node has the color")
    both = gp.Variable(m, "both", type="positive", domain=[i, i, c, c], description="product of the two choices")
    both.up[i, j, c, c2] = 1

    one = gp.Equation(m, "one", domain=i)
    one[i] = gp.Sum(c, use[i, c]) == 1
    first = gp.Equation(m, "first", domain=[i, i, c, c])
    first[edge[i, j], c, c2].where[~c.sameAs(c2)] = both[i, j, c, c2] <= use[i, c]
    second = gp.Equation(m, "second", domain=[i, i, c, c])
    second[edge[i, j], c, c2].where[~c.sameAs(c2)] = both[i, j, c, c2] <= use[j, c2]
    product = gp.Equation(m, "product", domain=[i, i, c, c])
    product[edge[i, j], c, c2].where[~c.sameAs(c2)] = both[i, j, c, c2] >= use[i, c] + use[j, c2] - 1
    model = gp.Model(
        m,
        "contrast",
        equations=m.getEquations(),
        problem="MIP",
        sense="max",
        objective=gp.Sum([edge[i, j], c, c2], (w[c, c2] * both[i, j, c, c2]).where[~c.sameAs(c2)]),
    )
    model.solve(options=gp.Options(relative_optimality_gap=0, threads=4, time_limit=600))
    assert model.status == gp.ModelStatus.OptimalGlobal, model.status
    return {
        "objective": model.objective_value,
        "color": {int(a): "#" + b for (a, b), v in use.toDict().items() if v > 0.5},
    }


if __name__ == "__main__":
    print(solve())
