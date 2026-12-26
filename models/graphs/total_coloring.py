"""Coloring the nodes and edges of a graph with few colors (Totalcoloring.ipynb).

The constraint of the notebook for two edges with a common node allows a color only once among both edges and their
three nodes. This is stricter than a total coloring, in which the nodes at the far ends may have the same color as each
other or as the other edge. The result 14 is therefore not the total chromatic number of the graph.
"""

import gamspy as gp
from _graphs import turan_graph


def solve():
    edges = turan_graph()
    both = edges + [(b, a) for a, b in edges]
    m = gp.Container()
    i = gp.Set(m, "i", records=range(1, 9), description="nodes")
    j, k = gp.Alias(m, "j", i), gp.Alias(m, "k", i)
    c = gp.Set(m, "c", records=[f"c{q}" for q in range(1, 17)], description="colors")
    edge = gp.Set(m, "edge", domain=[i, i], records=edges)
    pair = gp.Set(
        m,
        "pair",
        domain=[i, i, i],
        records=[(a, b, d) for a, b in both for a2, d in both if a == a2 and b < d],
        description="edges i-j and i-k with the common node i",
    )
    node = gp.Variable(m, "node", type="binary", domain=[i, c], description="node has the color")
    line = gp.Variable(m, "line", type="binary", domain=[i, i, c], description="edge (i < j) has the color")
    used = gp.Variable(m, "used", type="positive", domain=c, description="color is used")
    used.up[c] = 1

    one_node = gp.Equation(m, "one_node", domain=i)
    one_node[i] = gp.Sum(c, node[i, c]) == 1
    one_line = gp.Equation(m, "one_line", domain=[i, i])
    one_line[edge[i, j]] = gp.Sum(c, line[i, j, c]) == 1
    different = gp.Equation(m, "different", domain=[i, i, i, c])
    different[pair[i, j, k], c] = (
        node[i, c]
        + node[j, c]
        + node[k, c]
        + line[i, j, c].where[edge[i, j]]
        + line[j, i, c].where[edge[j, i]]
        + line[i, k, c].where[edge[i, k]]
        + line[k, i, c].where[edge[k, i]]
        <= 1
    )
    use_node = gp.Equation(m, "use_node", domain=[i, c])
    use_node[i, c] = node[i, c] <= used[c]
    use_line = gp.Equation(m, "use_line", domain=[i, i, c])
    use_line[edge[i, j], c] = line[i, j, c] <= used[c]
    order = gp.Equation(m, "order", domain=c)
    order[c].where[gp.Ord(c) < gp.Card(c)] = used[c.lead(1)] <= used[c]
    model = gp.Model(m, "total", equations=m.getEquations(), problem="MIP", sense="min", objective=gp.Sum(c, used[c]))
    model.solve(options=gp.Options(relative_optimality_gap=0, threads=4, time_limit=600))
    assert model.status == gp.ModelStatus.OptimalGlobal, model.status
    return {
        "objective": round(model.objective_value, 6),
        "node_color": {int(a): b for (a, b), v in node.toDict().items() if v > 0.5},
        "edge_color": {f"{a}-{b}": q for (a, b, q), v in line.toDict().items() if v > 0.5},
    }


if __name__ == "__main__":
    print(solve())
