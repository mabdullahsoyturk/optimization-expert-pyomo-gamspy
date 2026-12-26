"""Reference values of the routing models: python oracle/a_routing.py <upstream checkout> [model ...]"""

import json

import a_harness
import pandas as pd
from a_harness import DATA, SOLVES, case, data, main, optimal, points, run

a_harness.LINEARIZATION = 2
FIRST_NODES = (
    "The first {} nodes of the instance printed in the notebook are used, because CP-SAT does not prove the optimum "
    "of the full instance. "
)


def nodes(name, count=None, skip=()):
    chosen = dict([(k, v) for k, v in points(name).items() if k not in skip][:count])
    return {"nodes": list(chosen), "data": chosen, "cars": range(4), "depot": 1}


@case("routing/cvrp", "CVRP_CP.ipynb, CP_VRP.ipynb", FIRST_NODES.format(14) + "Vehicle capacities 50, 45, 15, 35.")
def cvrp():
    capacity = ("{0: 100, 1: 190, 2: 130, 3: 70}", "{0: 50, 1: 45, 2: 15, 3: 35}")
    run("CVRP_CP.ipynb", [2, 4, 5], [capacity], inject={4: nodes("routing/cvrp.json", 14)})
    return {"objective": optimal()}


@case(
    "routing/cvrp_routing_library",
    "CVRP_log.ipynb",
    "Local search result of the routing library (1 second limit), also printed in the notebook. The MIP proves that "
    "it is optimal.",
)
def cvrp_routing_library():
    space = run("CVRP_log.ipynb", [2])
    matrix = space["create_data_model"]()["distance_matrix"]
    routes = space["out_df"]["route"]
    return {"objective": sum(matrix[i][j] for r in routes for i, j in zip(r, r[1:]))}


@case(
    "routing/cvrp_distance_limits",
    "Comparison_Distance_Exceed_of_CVRP_CP.ipynb",
    FIRST_NODES.format(12) + "Vehicle capacities 40, 45, 35, 25 and a distance limit of 100.",
)
def cvrp_distance_limits():
    patches = [
        ("cap = {0: 150, 1: 190, 2: 130, 3: 100}", "cap = {0: 40, 1: 45, 2: 35, 3: 25}"),
        ("threshhold = 178", "threshhold = 100"),
    ]
    run(
        "Comparison_Distance_Exceed_of_CVRP_CP.ipynb",
        [2, 4, 6, 8, 10, 12],
        patches,
        inject={4: nodes("routing/cvrp_distance_limits.json", 12)},
    )
    return {name: optimal(k) for k, name in enumerate(["total_excess", "total_distance", "longest_route", "balance"])}


@case(
    "routing/cvrptw",
    "CVRPTW_CP.ipynb",
    "Nodes 1 and 4 to 12 of the instance printed in the notebook are used, because CP-SAT does not prove the optimum "
    "of the full instance. Three vehicles with capacities 45, 60, 50. The time windows are drawn with seed 0.",
)
def cvrptw():
    windows = {int(n): {"w1": tuple(a), "w2": tuple(b)} for n, (a, b) in data("routing/cvrptw.json")["windows"].items()}
    capacity = ("{0: 120, 1: 190, 2: 150, 3: 170, 4: 150, 5: 160}", "{0: 45, 1: 60, 2: 50}")
    run(
        "CVRPTW_CP.ipynb",
        [2, 4, 5],
        [capacity, ("distance(1, 2, data)", "pass")],
        inject={4: nodes("routing/cvrptw.json", 10, skip=(2, 3)), 5: {"window": windows}},
    )
    return {"objective": optimal()}


@case(
    "routing/covering_vrp",
    "CCVRP_CP.ipynb, TTP_CP.ipynb",
    "The TSP uses all 50 nodes. For the other variants the first 14 nodes are used, because CP-SAT does not prove the"
    " optimum of the full instance; vehicle capacities 45, 55, 40, 35, at most 5 nodes per route, distance limit 160,"
    " balance 30.",
)
def covering_vrp():
    run("CCVRP_CP.ipynb", [2, 4, 7], inject={4: nodes("routing/covering_vrp.json")})
    out = {"tsp": optimal()}
    small = nodes("routing/covering_vrp.json", 14)
    capacity = ("{0: 150, 1: 190, 2: 130, 3: 170}", "{0: 45, 1: 55, 2: 40, 3: 35}")
    size = ("for i in nodes) <= 7)", "for i in nodes) <= 5)")
    run("CCVRP_CP.ipynb", [2, 4, 9, 11, 13], [capacity, size, ("<= 230", "<= 160")], inject={4: small})
    out |= {name: optimal(k) for k, name in enumerate(["cvrp", "covering", "covering_limited"])}
    balance = [size, ("<= 100)", "<= 30)"), (">= -100)", ">= -30)")]
    run("TTP_CP.ipynb", [4, 6, 17], balance, inject={6: small})
    return out | {"covering_balanced": optimal()}


@case(
    "routing/time_dependent_vrp",
    "TDCPVRP_V2.ipynb",
    "The first ten customers and three vehicles of the notebook. For the full instance CP-SAT proves the printed "
    "value 157, which the MIP also finds but does not prove.",
)
def time_dependent_vrp():
    patches = [("n = len(df)", "df = df.head(11)"), ("93, 3: 73, 4: 71}", "93}")]
    run("TDCPVRP_V2.ipynb", [2, 4, 5, 6, 7], patches)
    return {"objective": optimal()}


@case("routing/tsp_circuit", "AddCircuit_Advanced_CP.ipynb", "Random points drawn with seed 0.")
def tsp_circuit():
    raw = data("routing/tsp_circuit.json")
    df = pd.DataFrame({"X": raw["x"], "Y": raw["y"]})
    connect = {(i, j): d for i, j, d in raw["graph"]}
    run("AddCircuit_Advanced_CP.ipynb", [1, 3, 4, 6, 8], inject={4: {"df": df}, 8: {"connect": connect}})
    return {"objective": optimal(0), "objective_graph": optimal(1)}


@case("routing/tsp_precedence", "precedence_AddCircuit_Advanced_CP.ipynb")
def tsp_precedence():
    connect = {(i, j): d for i, j, d in data("routing/tsp_circuit.json")["graph"]}
    run("precedence_AddCircuit_Advanced_CP.ipynb", [2, 4, 5, 6], inject={6: {"connect": connect}})
    return {"objective": optimal()}


@case(
    "routing/large_tsp",
    "Large_TSP_CP.ipynb",
    "Random points drawn with seed 0. The tour over the 64 cell centres has many optimal solutions; the end points "
    "found by this run are stored in data/routing/large_tsp.json and are used for the second stage of the model.",
)
def large_tsp():
    raw = data("routing/large_tsp.json")
    df = pd.DataFrame({"X": raw["x"], "Y": raw["y"]})
    stage = "expressions = [v * dist(pos[i], pos[j]) for (i, j), v in U.items()]"
    space = run("Large_TSP_CP.ipynb", [0, 1, 2, 3, 5, 6, 7], [(stage, stage)], inject={2: {"df": df}})
    raw["ends"] = [[int(v) for v in space["s_nodes"][r]] for r in range(64)]
    lines = [f'"{key}": {json.dumps(value)}' for key, value in raw.items()]
    (DATA / "routing" / "large_tsp.json").write_text("{\n" + ",\n".join(lines) + "\n}\n")
    return {"cell_tour": optimal(0), "path_length": sum(optimal(k) for k in range(1, len(SOLVES)))}


@case(
    "routing/waiting_paths",
    "routing_shortest_path_waiting_CP_V3.ipynb",
    "Destinations as printed in the notebook, coordinates drawn with seed 0.",
)
def waiting_paths():
    raw = data("routing/waiting_paths.json")
    df = pd.DataFrame({"X": raw["x"] + [0, 0.5], "Y": raw["y"] + [1, 1]})
    destination = {int(n): d for n, d in raw["destination"].items()}
    run(
        "routing_shortest_path_waiting_CP_V3.ipynb",
        [1, 2, 3, 6, 7, 8],
        inject={6: {"df": df, "destination": destination}},
    )
    return {"objective": optimal()}


@case(
    "routing/wiring",
    "VRP_Circuit_CP_Wiring.ipynb, VRP_Circuit_CP_Wiring_nocross.ipynb",
    "The second notebook prints 3392. `objective_no_crossing` is the second notebook with its two commented-out lines"
    " that forbid crossings activated.",
)
def wiring():
    run("VRP_Circuit_CP_Wiring.ipynb", [2, 3, 4, 5, 6])
    out = {"objective": optimal()}
    run("VRP_Circuit_CP_Wiring_nocross.ipynb", [2, 3, 4, 5, 6])
    out["objective_longer"] = optimal()
    active = [
        ("#for [(i,j,c),(i1,j1,c1) ] in ban_cross:", "for [(i,j,c),(i1,j1,c1) ] in ban_cross:"),
        ("#  model.Add(U[i,j,c]+U[i1,j1,c1] <= 1)", "  model.Add(U[i,j,c]+U[i1,j1,c1] <= 1)"),
    ]
    run("VRP_Circuit_CP_Wiring_nocross.ipynb", [2, 3, 4, 5, 6], active)
    return out | {"objective_no_crossing": optimal()}


@case("routing/boat_tour", "BoatTour.ipynb", "The notebook prints the same value, 5040.")
def boat_tour():
    run("BoatTour.ipynb", [3, 4, 5])
    return {"objective": optimal()}


@case("routing/storage_routing", "storage_routing.ipynb")
def storage_routing():
    space = run("storage_routing.ipynb", [2, 3, 4, 5])
    out = {"objective": optimal()}
    space = run("storage_routing.ipynb", [2, 3, 4, 6])
    visited = sum(space["solver"].value(v) for v in space["select"].values())
    return out | {"objective_ordered": optimal(), "nodes_ordered": visited}


@case(
    "routing/metro_stations",
    "Metro map -V3-github.ipynb",
    "The random factor between 1 and 1.01 on the arc costs is replaced by 1.",
)
def metro_stations():
    space = run("Metro map -V3-github.ipynb", [0, 2, 3, 4], [("(random.random() * 0.01 + 1)", "1")])
    instance = space["instance"]
    return {"objective": round(space["value"](instance.obj), 6)}


if __name__ == "__main__":
    main()
