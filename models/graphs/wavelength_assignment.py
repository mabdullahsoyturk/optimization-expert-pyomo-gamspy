"""Routing and wavelength assignment in an optical network (Routin_Wavelength_Assignment_CP.ipynb).

Eight connections are routed through the graph of the dodecahedron with three wavelengths; connections that share a link
need different wavelengths. AddCircuit becomes a flow from source to target. Separate cycles would only block links and
are dropped from the reported routes, so no subtour constraints are needed.
"""

import gamspy as gp
from _graphs import dodecahedral_graph

DEMANDS = [(19, 10), (12, 15), (1, 14), (16, 10), (3, 11), (11, 12), (15, 10), (3, 11)]


def solve():
    edges = dodecahedral_graph()
    demands = {f"demand{k}": d for k, d in enumerate(DEMANDS)}
    m = gp.Container()
    n = gp.Set(m, "n", records=range(20), description="nodes")
    j = gp.Alias(m, "j", n)
    k = gp.Set(m, "k", records=list(demands), description="connections")
    k2 = gp.Alias(m, "k2", k)
    w = gp.Set(m, "w", records=["w1", "w2", "w3"], description="wavelengths")
    edge = gp.Set(m, "edge", domain=[n, n], records=edges)
    arc = gp.Set(m, "arc", domain=[n, n], records=edges + [(b, a) for a, b in edges])
    source = gp.Set(m, "source", domain=[k, n], records=[(q, d[0]) for q, d in demands.items()])
    target = gp.Set(m, "target", domain=[k, n], records=[(q, d[1]) for q, d in demands.items()])
    route = gp.Variable(m, "route", type="binary", domain=[n, n, k])
    color = gp.Variable(m, "color", type="binary", domain=[k, w], description="wavelength of the connection")
    accept = gp.Variable(m, "accept", type="binary", domain=k)

    flow = gp.Equation(m, "flow", domain=[n, k])
    flow[n, k] = gp.Sum(arc[n, j], route[n, j, k]) - gp.Sum(arc[j, n], route[j, n, k]) == (
        accept[k].where[source[k, n]] - accept[k].where[target[k, n]]
    )
    once = gp.Equation(m, "once", domain=[n, k], description="a route visits a node at most once")
    once[n, k] = gp.Sum(arc[n, j], route[n, j, k]) <= accept[k]
    one_color = gp.Equation(m, "one_color", domain=k)
    one_color[k] = gp.Sum(w, color[k, w]) == accept[k]
    conflict = gp.Equation(m, "conflict", domain=[n, n, k, k, w])
    conflict[edge[n, j], k, k2, w].where[gp.Ord(k) < gp.Ord(k2)] = (
        color[k, w] + color[k2, w] + route[n, j, k] + route[j, n, k] + route[n, j, k2] + route[j, n, k2] <= 3
    )
    model = gp.Model(
        m, "optical", equations=m.getEquations(), problem="MIP", sense="max", objective=gp.Sum(k, accept[k])
    )
    model.solve(options=gp.Options(relative_optimality_gap=0, threads=4, time_limit=600))
    assert model.status == gp.ModelStatus.OptimalGlobal, model.status

    following = {(q, a): b for (a, b, q), v in route.toDict().items() if v > 0.5}
    wavelength = {q: b for (q, b), v in color.toDict().items() if v > 0.5}
    routes = {}
    for q in wavelength:
        path = [str(demands[q][0])]
        while path[-1] != str(demands[q][1]):
            path.append(following[q, path[-1]])
        routes[q] = path
    blocked = [(wavelength[q], *sorted(link)) for q, path in routes.items() for link in zip(path, path[1:])]
    assert len(blocked) == len(set(blocked))
    return {"objective": round(model.objective_value), "wavelength": wavelength, "routes": routes}


if __name__ == "__main__":
    print(solve())
