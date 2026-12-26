"""Reference values of the graph models: python oracle/a_graphs.py <upstream checkout> [model ...]"""

import itertools
import math

import matplotlib.colors as mcolors
import pandas as pd
from a_harness import UPSTREAM, case, data, main, optimal, run


@case(
    "graphs/critical_nodes",
    "CND-github.ipynb",
    "The saved run of the notebook has a gap of 1 percent and prints no objective.",
)
def critical_nodes():
    space = run(
        "CND-github.ipynb",
        [0, 1, 2, 3, 4, 5, 6, 7, 8],
        [("pd.read_csv('24ieee.csv')", "pd.read_csv(path)")],
        inject={1: {"path": UPSTREAM / "24ieee.csv"}},
    )
    return {"objective": round(space["value"](space["instance"].obj), 6)}


@case(
    "graphs/graph_island",
    "Graph-Island.ipynb",
    "The links that are cut are the ones printed in the notebook (one was drawn twice). The notebook prints the same "
    "values.",
)
def graph_island():
    space = run("Graph-Island.ipynb", [0, 1, 2])
    first = space["value"](space["instance"].obj)
    removed = [(40, 42), (30, 31), (20, 22), (12, 13), (28, 30), (28, 29), (28, 29)]
    patch = ("index = random.randint(1, len(A) - 1)", "index = A.index(chosen[i])")
    space = run("Graph-Island.ipynb", [0, 1, 2, 3, 4], [patch], inject={3: {"chosen": removed}})
    return {"objective": first, "objective_cut": space["value"](space["instance"].obj)}


@case(
    "graphs/earthquake",
    "earthquake.ipynb",
    "Synthetic network, because the terms of the network in the upstream repository are unclear. The notebook sets "
    "the distance of all directly connected pairs to the length of the last link. `objective_own_length` is the same "
    "code with the length of the link itself; in this instance both values are equal.",
)
def earthquake():
    values = data("graphs/earthquake.json")
    names = {
        "df": pd.DataFrame(values["nodes"], columns=["node", "X", "Y"]),
        "net": pd.DataFrame(values["links"], columns=["f", "t", "L"]),
    }
    patches = [("population[n] = 50 * random.randint(10, 200)", "population[n] = given[n - 1]")]
    own = ("dist[f, t], dist[t, f] = L, L", "dist[f, t] = dist[t, f] = connect[f, t]")
    out = {}
    for key, extra in (("objective", []), ("objective_own_length", [own])):
        space = run(
            "earthquake.ipynb",
            [0, 2, 3, 4, 6],
            patches + extra,
            inject={2: names | {"given": values["population"]}},
        )
        out[key] = space["value"](space["instance"].obj)
    return out


@case(
    "graphs/max_distance",
    "max distance.ipynb",
    "Best value over all colorings by enumeration: nodes of the same part of the graph are interchangeable, so it is "
    "enough to try every multiset of colors per part. The notebook prints the same value, found with a gap of 10 "
    "percent.",
    kind="derived",
)
def max_distance():
    colors = run("max distance.ipynb", [0, 1])["KOLOR"][1:9]
    rgb = [mcolors.to_rgb(c) for c in colors]
    w = [[math.dist(a, b) for b in rgb] for a in rgb]
    pairs, triples = (list(itertools.combinations_with_replacement(range(8), size)) for size in (2, 3))
    between = {(p, q): sum(w[a][b] for a in p for b in q) for p in pairs + triples for q in triples}
    return {
        "objective": max(between[p, q] + between[p, r] + between[q, r] for p in pairs for q in triples for r in triples)
    }


@case(
    "graphs/max_independent_set",
    "April Fools day max independent set.ipynb",
    "The Pappus graph is bipartite, so its two halves are the maximum independent sets.",
)
def max_independent_set():
    space = run("April Fools day max independent set.ipynb", [0, 1, 2, 4], [("KOLOR[n]", "n")])
    return {
        "objective": round(space["OF0"]),
        "count": space["counter"] - 1,
        "next_size": round(space["value"](space["instance"].obj)),
    }


@case("graphs/vertex_coloring", "vertexcoloring.ipynb", "The notebook prints the same value.")
def vertex_coloring():
    space = run("vertexcoloring.ipynb", [0, 1, 2])
    return {"objective": round(space["value"](space["instance"].obj), 6)}


@case(
    "graphs/edge_coloring",
    "Edgecoloring.ipynb",
    "The saved output of the notebook shows six used colors, which is also the largest node degree.",
)
def edge_coloring():
    space = run("Edgecoloring.ipynb", [0, 1, 2])
    return {"objective": round(space["value"](space["instance"].obj), 6)}


@case(
    "graphs/total_coloring",
    "Totalcoloring.ipynb",
    "Value printed in the notebook. Its constraint is stricter than a total coloring, so 14 is not the total "
    "chromatic number.",
    kind="published",
)
def total_coloring():
    return {"objective": 14}


@case(
    "graphs/wavelength_assignment",
    "Routin_Wavelength_Assignment_CP.ipynb",
    "The notebook prints the same value for the same demands.",
)
def wavelength_assignment():
    demands = {0: [19, 10], 1: [12, 15], 2: [1, 14], 3: [16, 10], 4: [3, 11], 5: [11, 12], 6: [15, 10], 7: [3, 11]}
    status = ("solver.StatusName(), ", "")
    run("Routin_Wavelength_Assignment_CP.ipynb", [1, 4, 5, 8], [status], inject={8: {"demands": demands}})
    return {"objective": optimal()}


@case("graphs/pcb", "PCB.py", "Feasibility problem; only the status and the number of covered cells are compared.")
def pcb():
    space = run("PCB.py")
    optimal()
    return {"feasible": True, "cells": sum(space["solver"].value(v) for v in space["select"].values())}


if __name__ == "__main__":
    main()
