"""Locating ten rescue teams in a road network after an earthquake (earthquake.ipynb).

Every node must be within distance 60 of a team, and the population within distance 20 is maximized. The network of the
notebook is the Chicago Sketch data, which is not included; a synthetic network with 200 nodes and random populations is
used (see data file and oracle/a_make_data.py).

The notebook gives all directly connected pairs the length of the last link in the file instead of their own length.
`objective` is that model, `objective_own_length` uses the length of the link.
"""

import heapq
import json
from pathlib import Path

import gamspy as gp

DATA = Path(__file__).resolve().parents[2] / "data" / "graphs" / "earthquake.json"
COVER_DISTANCE, REACH_DISTANCE, TEAMS = 60, 20, 10


def shortest_paths(links):
    neighbours = {}
    for f, t, length in links:
        neighbours.setdefault(f, {})[t] = length
        neighbours.setdefault(t, {})[f] = length
    lengths = {}
    for source in neighbours:
        done, heap = {}, [(0, source)]
        while heap:
            d, node = heapq.heappop(heap)
            if node not in done:
                done[node] = d
                for other, length in neighbours[node].items():
                    heapq.heappush(heap, (d + length, other))
        lengths |= {(source, node): d for node, d in done.items() if node != source}
    return lengths


def solve():
    data = json.loads(DATA.read_text())
    links = data["links"]
    paths = shortest_paths(links)
    own = {(f, t): length for a, b, length in links for f, t in ((a, b), (b, a))}
    last = links[-1][2]

    m = gp.Container()
    i = gp.Set(m, "i", records=range(1, len(data["population"]) + 1), description="nodes")
    j = gp.Alias(m, "j", i)
    population = gp.Parameter(m, "population", domain=i, records=[(k + 1, v) for k, v in enumerate(data["population"])])
    near = gp.Set(m, "near", domain=[i, i], description="within the distance that must be covered")
    reachable = gp.Set(m, "reachable", domain=[i, i], description="within the distance that is rewarded")
    select = gp.Variable(m, "select", type="binary", domain=i, description="team at the node")
    reach = gp.Variable(m, "reach", type="binary", domain=i)

    cover = gp.Equation(m, "cover", domain=i)
    cover[i] = select[i] + gp.Sum(near[i, j], select[j]) >= 1
    define_reach = gp.Equation(m, "define_reach", domain=i)
    define_reach[i] = select[i] + gp.Sum(reachable[i, j], select[j]) >= reach[i]
    teams = gp.Equation(m, "teams")
    teams[...] = gp.Sum(i, select[i]) <= TEAMS
    model = gp.Model(
        m,
        "rescue",
        equations=m.getEquations(),
        problem="MIP",
        sense="max",
        objective=1e-5 * gp.Sum(i, population[i] * reach[i]),
    )

    def run(distance):
        near.setRecords([p for p, d in distance.items() if d <= COVER_DISTANCE])
        reachable.setRecords([p for p, d in distance.items() if d <= REACH_DISTANCE])
        model.solve(options=gp.Options(relative_optimality_gap=0, threads=4, time_limit=600))
        assert model.status == gp.ModelStatus.OptimalGlobal, model.status
        return model.objective_value, [int(n) for n, v in select.toDict().items() if v > 0.5]

    objective, nodes = run(paths | dict.fromkeys(own, last))
    objective_own, nodes_own = run(paths | own)
    return {
        "objective": objective,
        "nodes": nodes,
        "objective_own_length": objective_own,
        "nodes_own_length": nodes_own,
    }


if __name__ == "__main__":
    print(solve())
