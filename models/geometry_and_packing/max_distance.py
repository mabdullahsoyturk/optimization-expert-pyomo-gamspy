"""Longest path between two nodes of a layered graph (MaxDistance-Github-V2.ipynb).

Undirected edges with subtour cuts replace the directed arcs and the flow of the notebook. The coordinates come from
the networkx layout and are stored in data/max_distance.json.
"""

import json
from pathlib import Path

import gamspy as gp

DATA = Path(__file__).resolve().parents[2] / "data" / "max_distance.json"


def components(edges, nodes):
    near = {n: [] for n in nodes}
    for a, b in edges:
        near[a].append(b)
        near[b].append(a)
    found, seen = [], set()
    for start in nodes:
        if start not in seen and near[start]:
            stack, part = [start], set()
            while stack:
                node = stack.pop()
                if node not in part:
                    part.add(node)
                    stack += near[node]
            seen |= part
            found.append(part)
    return found


def solve(start="4", end="22"):
    data = json.loads(DATA.read_text())
    m = gp.Container()
    i = gp.Set(m, "i", records=range(len(data["position"])), description="nodes")
    j, i2 = gp.Alias(m, "j", i), gp.Alias(m, "i2", i)
    k = gp.Set(m, "k", records=[f"k{n}" for n in range(1000)], description="subtours")
    edge = gp.Set(m, "edge", domain=[i, j], records=data["edges"])
    x = gp.Parameter(m, "x", domain=i, records=[(n, p[0]) for n, p in enumerate(data["position"])])
    y = gp.Parameter(m, "y", domain=i, records=[(n, p[1]) for n, p in enumerate(data["position"])])
    length = gp.Parameter(m, "length", domain=[i, j])
    length[edge[i, j]] = gp.math.sqrt(gp.math.sqr(x[i] - x[j]) + gp.math.sqr(y[i] - y[j]))
    inside = gp.Set(m, "inside", domain=[k, i], description="nodes of subtour k")

    on = gp.Variable(m, "on", "binary", [i, j], description="edge is on the path")
    visit = gp.Variable(m, "visit", "binary", i)
    ends = i.sameAs(start) | i.sameAs(end)
    visit.fx[i].where[ends] = 1
    degree = gp.Equation(m, "degree", domain=i)
    degree[i] = gp.Sum(edge[i, j], on[i, j]) + gp.Sum(edge[j, i], on[j, i]) == 2 * visit[i] - gp.Number(1).where[ends]
    connected = gp.Equation(m, "connected", domain=[k, i], description="the path crosses the border of a subtour twice")
    connected[inside[k, i]] = gp.Sum(edge[i2, j].where[inside[k, i2] ^ inside[k, j]], on[i2, j]) >= 2 * visit[i]
    path = gp.Model(
        m,
        "path",
        equations=m.getEquations(),
        problem="MIP",
        sense=gp.Sense.MAX,
        objective=gp.Sum(edge, length[edge] * on[edge]),
    )
    cuts = []
    while True:
        path.solve(options=gp.Options(relative_optimality_gap=0, threads=4))
        assert path.status == gp.ModelStatus.OptimalGlobal
        parts = components([e for e, level in on.toDict().items() if level > 0.5], i.toList())
        loops = [part for part in parts if start not in part]
        if not loops:
            return {"objective": path.objective_value}
        cuts += loops
        inside.setRecords([(f"k{n}", node) for n, part in enumerate(cuts) for node in part])


if __name__ == "__main__":
    print(solve())
