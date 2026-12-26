"""Critical node detection: remove five nodes so that few links of a network stay connected (CND-github.ipynb)."""

import json
from pathlib import Path

import gamspy as gp

DATA = Path(__file__).resolve().parents[2] / "data" / "graphs" / "critical_nodes.json"
BUDGET = 5


def solve():
    edges = sorted({tuple(sorted(e)) for e in json.loads(DATA.read_text())["edges"]})
    m = gp.Container()
    i = gp.Set(m, "i", records=range(1, max(b for _, b in edges) + 1), description="nodes")
    j, k = gp.Alias(m, "j", i), gp.Alias(m, "k", i)
    link = gp.Set(m, "link", domain=[i, i], records=edges)
    connected = gp.Variable(m, "connected", type="binary", domain=[i, i], description="i and j (i < j) are connected")
    remove = gp.Variable(m, "remove", type="binary", domain=i)

    intact = gp.Equation(m, "intact", domain=[i, i])
    intact[link[i, j]] = connected[i, j] + remove[i] + remove[j] >= 1
    triple = (gp.Ord(i) < gp.Ord(j)) & (gp.Ord(j) < gp.Ord(k))
    transitive = [gp.Equation(m, f"transitive_{q}", domain=[i, i, i]) for q in (1, 2, 3)]
    transitive[0][i, j, k].where[triple] = connected[i, j] + connected[j, k] - connected[i, k] <= 1
    transitive[1][i, j, k].where[triple] = connected[i, j] - connected[j, k] + connected[i, k] <= 1
    transitive[2][i, j, k].where[triple] = -connected[i, j] + connected[j, k] + connected[i, k] <= 1
    budget = gp.Equation(m, "budget")
    budget[...] = gp.Sum(i, remove[i]) <= BUDGET

    model = gp.Model(
        m,
        "critical",
        equations=m.getEquations(),
        problem="MIP",
        sense="min",
        objective=gp.Sum(link[i, j], connected[i, j]),
    )
    model.solve(options=gp.Options(relative_optimality_gap=0, threads=4))
    assert model.status == gp.ModelStatus.OptimalGlobal
    removed = [int(n) for n, v in remove.toDict().items() if v > 0.5]
    return {"objective": round(model.objective_value), "removed": removed}


if __name__ == "__main__":
    print(solve())
