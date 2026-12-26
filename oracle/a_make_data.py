"""Write the data files of the part `a` models: python oracle/a_make_data.py <upstream checkout>

Most notebooks draw random data without a seed. If the saved notebook output shows the complete data, that instance is
used. Otherwise one instance is drawn here with the seed given below. Layout coordinates come from networkx 3 with
the seed of the notebook.
"""

import ast
import json
import random
import re
import sys
from pathlib import Path

import networkx as nx
import numpy as np

UPSTREAM = Path(sys.argv[1])
DATA = Path(__file__).resolve().parent.parent / "data"


def output(notebook, cell, index=0):
    out = json.loads((UPSTREAM / notebook).read_text())["cells"][cell]["outputs"][index]
    return "".join(out.get("text", []) or out["data"]["text/plain"])


def printed_dict(notebook, cell):
    for out in range(5):
        text = output(notebook, cell, out)
        if "{" in text:
            return ast.literal_eval(text[text.index("{") :])
    raise ValueError(notebook)


def printed_table(notebook, cell):
    """Rows of a printed data frame without its index."""
    rows = [line.split() for line in output(notebook, cell).splitlines()]
    return [[float(v) for v in r[1:]] for r in rows if r and re.fullmatch(r"\d+", r[0])]


def write(name, **content):
    path = DATA / name
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [f'"{key}": {json.dumps(value)}' for key, value in content.items()]
    path.write_text("{\n" + ",\n".join(lines) + "\n}\n")
    print(name, {k: len(v) if hasattr(v, "__len__") else v for k, v in content.items()})


def layout_distances(graph, seed, both=True):
    pos = nx.spring_layout(graph, seed=seed)
    dist = {}
    for i, j in graph.edges():
        d = int(1000 * np.sqrt((pos[i][0] - pos[j][0]) ** 2 + (pos[i][1] - pos[j][1]) ** 2))
        dist[int(i), int(j)] = dist[int(j), int(i)] = d
    return [[i, j, d] for (i, j), d in dist.items()]


# routing
write("routing/cvrp.json", nodes=printed_dict("CVRP_CP.ipynb", 3))
write("routing/cvrp_distance_limits.json", nodes=printed_dict("Comparison_Distance_Exceed_of_CVRP_CP.ipynb", 3))
random.seed(0)
nodes = printed_dict("CVRPTW_CP.ipynb", 3)
windows = {}
for n in nodes:
    st, length = 60 * random.randint(5, 9), 30 * random.randint(2, 7)
    st2, length2 = 60 * random.randint(12, 17), 30 * random.randint(3, 6)
    windows[n] = [[st, st + length], [st2, st2 + length2]]
write("routing/cvrptw.json", nodes=nodes, windows=windows)

source = "".join(json.loads((UPSTREAM / "CCVRP_CP.ipynb").read_text())["cells"][14]["source"])
write("routing/covering_vrp.json", nodes=ast.literal_eval(source[source.index("{") : source.index("}") + 1]))

random.seed(0)
xy = [[random.random() for _ in range(10)] for _ in range(2)]
write(
    "routing/tsp_circuit.json",
    x=xy[0],
    y=xy[1],
    graph=layout_distances(nx.gnm_random_graph(10, 30, seed=2010), 2010),
)

random.seed(0)
write(
    "routing/large_tsp.json",
    x=[round(random.random(), 5) for _ in range(2000)],
    y=[round(random.random(), 5) for _ in range(2000)],
)

destination = printed_dict("routing_shortest_path_waiting_CP_V3.ipynb", 4)
random.seed(0)
write(
    "routing/waiting_paths.json",
    x=[random.random() for _ in range(50)],
    y=[random.random() for _ in range(50)],
    destination=destination,
)

# supply chain
random.seed(0)
write("supply_chain/yield_selection.json", value=[random.randint(1, 10) for _ in range(50)])
write("supply_chain/covering_tour.json", points=printed_table("CSP-git-V1.ipynb", 1))

# assignment
random.seed(0)
professors, students = range(1, 9), range(1, 51)
P, Q, cap = [], [[0] * 50 for _ in range(8)], []
a, b = list(students), list(professors)
for _ in professors:
    cap.append(random.randint(5, 10))
    random.shuffle(a)
    P.append(list(a))
for j in range(50):
    random.shuffle(b)
    for i in range(8):
        Q[i][j] = b[i]
write("assignment/student_professor.json", capacity=cap, P=P, Q=Q)
write("assignment/secret_santa.json", distance=layout_distances(nx.complete_graph(16), 2010))

# graphs
edges = [[int(v) for v in line.split(",")[:2]] for line in (UPSTREAM / "24ieee.csv").read_text().splitlines()[1:]]
write("graphs/critical_nodes.json", edges=edges)
random.seed(0)
n = 200
xy = [(round(100 * random.random()), round(100 * random.random())) for _ in range(n)]
graph = nx.Graph()
length = {(i, j): float(np.hypot(xy[i][0] - xy[j][0], xy[i][1] - xy[j][1])) for i in range(n) for j in range(i)}
graph.add_weighted_edges_from((i, j, d) for (i, j), d in length.items())
links = set(map(tuple, nx.minimum_spanning_tree(graph).edges())) | {e for e, d in length.items() if 0 < d < 7}
links = sorted({(max(e), min(e)) for e in links})
write(
    "graphs/earthquake.json",
    nodes=[[i + 1, 1000 * x, 1000 * y] for i, (x, y) in enumerate(xy)],
    links=[[i + 1, j + 1, round(max(length[i, j], 0.5), 3)] for i, j in links],
    population=[50 * random.randint(10, 200) for _ in range(n)],
)

random.seed(1)  # set in the notebook
write("assignment/pairing.json", costs=[[random.randint(20, 100) for _ in range(10)] for _ in range(20)])

# machine learning
write("machine_learning/svm_primal_dual.json", rows=printed_table("EXample_SVM_Primal_Dual_Classification_.ipynb", 5))
random.seed(0)
write(
    "machine_learning/svm_kernel_necessity.json",
    x1=[round(-1 + 2 * random.random(), 6) for _ in range(200)],
    x2=[round(-1 + 2 * random.random(), 6) for _ in range(200)],
    test=np.random.RandomState(42).permutation(200)[:40].tolist(),  # noqa: NPY002, what train_test_split selects
)
write("machine_learning/svm_kernel_dual.json", rows=printed_table("Class_kernel_Dual_of_SVM_hard_constraint.ipynb", 2))
write("machine_learning/clustering.json", points=printed_table("Clustering_Kmean_class.ipynb", 10))
write("machine_learning/kmeans.json", points=[[int(v) for v in r] for r in printed_table("Kmeans_Class.ipynb", 2)])
random.seed(0)
write(
    "machine_learning/multi_curve_regression.json",
    x=[round(random.random(), 6) for _ in range(20)],
    y=[round(random.random(), 6) for _ in range(20)],
)
random.seed(0)
write(
    "machine_learning/projectile.json",
    x=[round(10 * random.random(), 6) for _ in range(10)],
    y=[round(10 * random.random(), 6) for _ in range(10)],
    launch=[round(5 * random.random(), 6) for _ in range(10)],
)
