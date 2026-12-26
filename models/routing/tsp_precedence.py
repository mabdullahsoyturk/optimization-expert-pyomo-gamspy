"""Travelling salesman tour with precedence constraints (precedence_AddCircuit_Advanced_CP.ipynb).

The position of every node on the tour (Miller, Tucker, Zemlin) orders the nodes and excludes subtours.
"""

import gamspy as gp
from _routing import OPTIONS, cycles, load, used_arcs

PRECEDENCE = [("0", "8"), ("1", "4"), ("2", "9")]
START = "0"


def solve():
    arcs = load("tsp_circuit.json")["graph"]
    count = 1 + max(a[0] for a in arcs)
    m = gp.Container()
    n = gp.Set(m, "n", records=range(count))
    i, j = gp.Alias(m, "i", n), gp.Alias(m, "j", n)
    arc = gp.Set(m, "arc", domain=[n, n], records=[a[:2] for a in arcs])
    before = gp.Set(m, "before", domain=[n, n], records=PRECEDENCE, description="i is visited before j")
    dist = gp.Parameter(m, "dist", domain=[n, n], records=arcs)

    x = gp.Variable(m, "x", type="binary", domain=[n, n], description="arc is used")
    position = gp.Variable(m, "position", type="positive", domain=n, description="position on the tour")
    position.lo[n], position.up[n] = 1, count
    position.fx[START] = 1

    leave = gp.Equation(m, "leave", domain=n)
    leave[n] = gp.Sum(arc[n, j], x[n, j]) == 1
    enter = gp.Equation(m, "enter", domain=n)
    enter[n] = gp.Sum(arc[i, n], x[i, n]) == 1
    order = gp.Equation(m, "order", domain=[n, n])
    order[arc[i, j]].where[~j.sameAs(START)] = position[i] + 1 <= position[j] + count * (1 - x[i, j])
    precedence = gp.Equation(m, "precedence", domain=[n, n])
    precedence[before[i, j]] = position[i] + 1 <= position[j]

    tsp = gp.Model(
        m,
        "tsp",
        equations=m.getEquations(),
        problem="MIP",
        sense="min",
        objective=gp.Sum(arc[i, j], dist[i, j] * x[i, j]),
    )
    tsp.solve(options=OPTIONS)
    assert tsp.status == gp.ModelStatus.OptimalGlobal
    return {"objective": round(tsp.objective_value), "tour": cycles(used_arcs(x))[0]}


if __name__ == "__main__":
    print(solve())
