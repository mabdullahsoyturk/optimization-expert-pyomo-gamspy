"""Reference values for the puzzle, geometry, technique and unlisted models (part b).

    UPSTREAM=<checkout of OptimizationExpert/Pyomo> python oracle/b_reference.py [model name ...]

Every case runs the upstream notebook or script through oracle/b_upstream.py and writes the values it compares to
oracle/expected_b.json; random instances are frozen in data/. Needs ortools, pyomo, highspy, ipopt (path in $IPOPT),
pandas, networkx and shapely. With model names as arguments only those cases are run again.
"""

import ast
import json
import random
import re
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pandas as pd
import pyomo.environ as pyo
from b_upstream import SOLVES, UPSTREAM, LocalSolver, count, cp_model, enumerate_values, is_unique, is_unique_pyomo, run

ROOT = Path(__file__).resolve().parent.parent
CASES = {}


def case(model, source, note=None, kind="executed", **tolerances):
    def register(function):
        CASES[model] = (function, source, note, kind, tolerances)
        return function

    return register


def save(name, data):
    (ROOT / "data" / name).write_text(json.dumps(data) + "\n")


def printed_solutions(ns):
    return int(re.search(r"Number of solutions found: (\d+)", ns["printed"]).group(1))


def rows(values, width):
    values = list(values)
    return [values[k : k + width] for k in range(0, len(values), width)]


# Logic puzzles


@case("logic_puzzles/zebra_cp", "zebra_CP.py", "The solution is unique.")
def zebra():
    ns = run("zebra_CP.py")
    value = ns["solver"].value
    tables = dict(
        zip(["colors", "nationalities", "drinks", "cigarettes", "pets"], "color nationality drink smoke pets".split())
    )
    found = {
        c: {e: next(k for k, h in enumerate(ns["Houses"], 1) if value(ns[f"x_{t}"][h, e])) for e in ns["categories"][c]}
        for c, t in tables.items()
    }
    assert is_unique(ns["model"], [v for t in tables.values() for v in ns[f"x_{t}"].values()])
    return found


@case("logic_puzzles/zebra_cp_v2", "zebra_CP_v2.py", "The solution is unique.")
def zebra_v2():
    ns = run("zebra_CP_v2.py")
    value, x = ns["solver"].value, ns["x_assign"]
    found = {c: {e: value(x[c, e]) for e in elements} for c, elements in ns["categories"].items()}
    assert is_unique(ns["model"], x.values())
    return found


@case(
    "logic_puzzles/hidato",
    "Hidato-git.ipynb",
    "The upstream objective is constant (99 moves); the numbers of the grid are compared. "
    "That the puzzle has a single solution was checked with a separate CP-SAT model.",
)
def hidato():
    ns = run("Hidato-git.ipynb", upto="for (i, j) in connect:\n    if value(instance.X[i, j]) > 0:")
    assert round(pyo.value(ns["instance"].obj1)) == 99
    grid = rows([round(v.value) for v in ns["instance"].U.values()], 10)
    model = cp_model.CpModel()
    order = {i: model.new_int_var(1, 100, "") for i in range(1, 101)}
    arcs = {(i, j): model.new_bool_var("") for i, j in ns["connect"]}
    first = next(i for i in order if ns["d_data"][i, "v"] == 1)
    last = next(i for i in order if ns["d_data"][i, "v"] == 100)
    model.add_circuit([(i, j, v) for (i, j), v in arcs.items()] + [(last, first, True)])
    for (i, j), v in arcs.items():
        if j != first:
            model.add(order[j] == order[i] + 1).only_enforce_if(v)
    for i, v in order.items():
        if ns["d_data"][i, "v"]:
            model.add(v == ns["d_data"][i, "v"])
    assert enumerate_values(model, order.values()) == [tuple(v for row in grid for v in row)]
    return {"grid": grid}


@case("logic_puzzles/hashi", "HAshi puzzle-git.ipynb", "The number of bridges on every line is unique at the optimum.")
def hashi():
    ns = run("HAshi puzzle-git.ipynb")
    instance, lines = ns["instance"], list(ns["lines"])
    objective = pyo.value(instance.obj1)
    built = {f"{i}-{j}": round(instance.X[i, j].value) for i, j in lines if instance.X[i, j].value > 0.5}
    instance.keep = pyo.Constraint(expr=instance.obj1.expr <= round(objective))
    instance.obj1.deactivate()
    for i, j in lines:
        for sense in (pyo.minimize, pyo.maximize):
            instance.del_component("probe")
            instance.probe = pyo.Objective(expr=instance.X[i, j], sense=sense)
            ns["opt"].solve(instance)
            assert round(instance.X[i, j].value) == built.get(f"{i}-{j}", 0)
    return {"objective": objective, "bridges": built}


@case("logic_puzzles/hitori_cp", "Hitori_CP.ipynb", "The solution is unique.")
def hitori():
    ns = run("Hitori_CP.ipynb")
    grid = ["".join(".#"[ns["solver"].value(v)] for v in row) for row in rows(ns["U"].values(), 12)]
    assert is_unique(ns["model"], ns["U"].values())
    return {"grid": grid}


@case("logic_puzzles/bonairo", "Bonairo puzzle .ipynb", "The solution is unique.")
def bonairo():
    ns = run("Bonairo puzzle .ipynb")
    u = ns["instance"].U
    expected = {
        "objective": pyo.value(ns["instance"].obj1),
        "grid": ["".join(str(round(v.value)) for v in row) for row in rows(u.values(), 12)],
    }
    assert is_unique_pyomo(ns["instance"], u.values())
    return expected


@case(
    "logic_puzzles/shikaku",
    "Shikaku-puzzle-github.ipynb",
    "The input file is missing upstream; the grid printed in the notebook was fed to it. The objective is the same for "
    "every solution, and the solutions differ, so only the objective is compared. The upstream model does not require "
    "rectangles.",
)
def shikaku():
    saved = [
        "0 0 6 0 0 0 0 3 0 0",
        "0 4 0 0 0 0 0 0 4 0",
        "4 0 3 0 0 0 0 3 0 4",
        "0 0 0 2 0 0 9 0 0 0",
        "0 0 0 0 2 3 0 0 0 0",
        "0 0 0 0 3 4 0 0 0 0",
        "0 0 0 2 0 0 6 0 0 0",
        "6 0 3 0 0 0 0 4 0 6",
        "0 6 0 0 0 0 0 0 6 0",
        "0 0 4 0 0 0 0 3 0 0",
    ]
    names = ["30x30-16.txt", "5x5-1.txt", "002_shikaku.txt", "003_shikaku.txt"]
    ns = run("Shikaku-puzzle-github.ipynb", *[(f'pd.read_csv("{n}")', "GRID") for n in names], GRID=pd.DataFrame(saved))
    return {"objective": pyo.value(ns["instance"].obj1)}


@case("logic_puzzles/suguru_cp", "Suguru_CP.ipynb", "The solution is unique.")
def suguru():
    ns = run("Suguru_CP.ipynb")
    grid = [[ns["solver"].value(ns["U"][ns["loc2cells"][x, y]]) for x in range(1, 10)] for y in range(1, 8)]
    assert is_unique(ns["model"], ns["U"].values())
    return {"grid": grid}


@case("logic_puzzles/numberlink", "Numberlink-V3-Git.ipynb")
def numberlink():
    ns = run("Numberlink-V3-Git.ipynb")
    return {"objective": pyo.value(ns["instance"].obj)}


@case("logic_puzzles/magic_square", "MagicSquare.ipynb")
def magic_square():
    ns = run("MagicSquare.ipynb")
    lines = [json.loads(line) for line in ns["printed"].splitlines() if line.startswith("[")]
    return {"solutions": printed_solutions(ns), "squares": sorted(rows(lines, 3))}


@case("logic_puzzles/mean_square", "MeanSquare.ipynb")
def mean_square():
    ns = run("MeanSquare.ipynb")
    value = ns["solver"].value
    return {"objective": ns["solver"].objective_value, "x_last": value(ns["x"][4]), "y_last": value(ns["y"][4])}


@case(
    "logic_puzzles/clock_cp",
    "Clock_CP.ipynb",
    "Upstream stops at one solution; its model was solved repeatedly, excluding every set of hours found.",
)
def clock():
    ns = run("Clock_CP.ipynb")
    found = [[n for n, v in enumerate(values, 1) if v] for values in enumerate_values(ns["model"], ns["u"].values())]
    return {"solutions": len(found), "hours": sorted(found)}


@case(
    "logic_puzzles/calculator_cp",
    "calculator_cp.py",
    "Upstream does not count the first press of +1 (the display starts at 1).",
)
def calculator():
    ns = run("calculator_cp.py", upto='if __name__ == "__main__":')
    primes = [n for n in range(900, 1001) if all(n % d for d in range(2, 32))]
    return {"keys": {str(p): len(ns["min_ops_sequence"](p)) for p in primes}}


@case("logic_puzzles/one_euro_coin", "1EuroCoin.ipynb")
def one_euro_coin():
    return {"solutions": printed_solutions(run("1EuroCoin.ipynb"))}


@case("logic_puzzles/empty_bucket", "Empty-Bucket-Github.ipynb")
def empty_bucket():
    return {"objective": pyo.value(run("Empty-Bucket-Github.ipynb")["instance"].obj)}


@case("logic_puzzles/project_family", "Project_Family_Advanced_CP.ipynb")
def family():
    ns = run("Project_Family_Advanced_CP.ipynb")
    ages = rows([int(v) for v in re.findall(r"\)=(\d+)", ns["printed"])], 12)
    assert SOLVES[-1][2] == cp_model.OPTIMAL
    return {"solutions": len(ages), "ages": sorted(ages)}


@case("logic_puzzles/game_master_mind", "game_Master_Mind_CP_Pyomo.ipynb", "CP-SAT and the MILP agree upstream.")
def master_mind():
    ns = run("game_Master_Mind_CP_Pyomo.ipynb")
    digits = [round(v.value) for v in ns["instance"].V.values()]
    assert digits == [ns["solver"].value(v) for v in ns["V"].values()]
    return {"objective": pyo.value(ns["instance"].obj1), "digits": digits}


@case("logic_puzzles/lcs", "LCS-git.ipynb")
def lcs():
    return {"objective": pyo.value(run("LCS-git.ipynb")["instance"].obj)}


@case(
    "logic_puzzles/max_path_sum",
    "maxpasssum_visual_multi.py",
    "Also covers maxpasssum.py (1074) and maxpasssum_visual.py (1074).",
)
def max_path_sum():
    for name in ("maxpasssum.py", "maxpasssum_visual.py"):
        run(name)
        assert SOLVES[0][1].objective_value == 1074
    run("maxpasssum_visual_multi.py")
    values = [solver.objective_value for _, solver, _ in SOLVES]
    assert all(status == cp_model.OPTIMAL for *_, status in SOLVES)
    return {"maximum": max(values), "minimum": min(v for v in values if v > 0)}


@case("logic_puzzles/pizza", "Pizza.ipynb", "Random customers frozen with random.seed(0) in data/pizza.json.")
def pizza():
    ns = run(
        "Pizza.ipynb",
        ("random.sample(elements, n)", "random.sample(sorted(elements), n)"),
        ("random.sample(elements - data[c, 'L'], n)", "random.sample(sorted(elements - data[c, 'L']), n)"),
    )
    save("pizza.json", [{k: sorted(ns["data"][c, k]) for k in "LD"} for c in ns["customers"]])
    return {"objective": SOLVES[-1][1].objective_value}


@case("logic_puzzles/easter_photo", "Easter Photo.ipynb")
def easter_photo():
    return {"objective": pyo.value(run("Easter Photo.ipynb")["instance"].obj)}


@case("logic_puzzles/tiling", "Tiling.py", "The solution is unique.")
def tiling():
    ns = run("Tiling.py", upto="plt.figure")
    corner = {i: f"r{a - 1}c{b - 1}" for i, (a, b, _) in enumerate(ns["cells"])}
    used = sorted("-".join(sorted((corner[i], corner[j]))) for (i, j, _), v in ns["u"].items() if ns["solver"].value(v))
    assert is_unique(ns["model"], ns["u"].values())
    return {"solutions": 1, "tilings": [used]}


@case("logic_puzzles/domino", "domino.ipynb", "Grid frozen with the upstream random.seed(0) in data/domino.json.")
def domino():
    ns = run("domino.ipynb")
    blocks = [list(b) for b in ns["data_blocks"]]
    save("domino.json", {"n": ns["N"], "blocks": blocks, "rows": ns["Trows"], "columns": ns["Tcols"]})
    assert SOLVES[-1][2] == cp_model.OPTIMAL
    return {"objective": ns["solver"].objective_value}


@case("logic_puzzles/rogo", "ROGO_of_AddCircuit_Advanced_CP.ipynb")
def rogo():
    ns = run("ROGO_of_AddCircuit_Advanced_CP.ipynb")
    assert SOLVES[-1][2] == cp_model.OPTIMAL
    return {"objective": ns["solver"].objective_value}


@case(
    "logic_puzzles/a_puzzle_a_day",
    "A_Puzzle_A_Day_git.ipynb",
    "Upstream stops at one covering. All coverings were counted by backtracking over the placements of its model; the "
    "upstream solution is one of them.",
    kind="derived",
)
def puzzle_a_day():
    ns = run("A_Puzzle_A_Day_git.ipynb")
    board, piece = ns["board"], {s: p for p, group in ns["comprehensive_shapes"].items() for s in group}
    cell = {(x, y): n for n, (x, y, _) in board.items()}
    placements = {}
    for s, n in ns["place"]:
        cells = frozenset(cell[board[n][0] + i, board[n][1] + j] for i, j in ns["all_shapes"][s])
        placements.setdefault(min(cells), []).append((piece[s], cells))
    upstream = {(piece[s], n) for (s, n), v in ns["place"].items() if ns["solver"].value(v)}
    assert len(upstream) == len(ns["comprehensive_shapes"])

    def search(free, pieces):
        if not free:
            return 1
        return sum(
            search(free - cells, pieces - {p})
            for p, cells in placements.get(min(free), [])
            if p in pieces and cells <= free
        )

    return {"solutions": search(frozenset(ns["candidates"]) - {*ns["actual_date"]}, frozenset(piece.values()))}


@case(
    "logic_puzzles/maze",
    "maze.ipynb",
    "Maze and costs frozen with seed 0 in data/maze.json. One upstream rule returns True for cells without neighbours "
    "(closed in by the added walls), which Pyomo rejects; it was changed to Constraint.Feasible. Arcs are looked up "
    "in a set instead of a list.",
)
def maze():
    ns = run(
        "maze.ipynb",
        ("return 0 == expr", "return Constraint.Feasible if isinstance(expr, int) else 0 == expr"),
        ("cost = {(i, j)", "CONNECT = set(connect)\ncost = {(i, j)"),
        (" in connect]", " in CONNECT]"),
    )
    save("maze.json", {"cells": len(ns["nodes"]), "cost": [[i, j, c] for (i, j), c in sorted(ns["cost"].items())]})
    assert ns["sink"] == [len(ns["nodes"]) - 1] and SOLVES[-1][2] == cp_model.OPTIMAL
    return {"shortest": pyo.value(ns["instance"].obj), "longest": ns["solver"].objective_value}


def loop_edges(ns):
    """Undirected edges of the loop, named h<row>_<column> or v<row>_<column>."""
    edges = set()
    for (i, j), v in ns["U"].items():
        if ns["solver"].value(v):
            (a, b), (c, d) = sorted((ns["nodes"][i], ns["nodes"][j]))
            edges.add(f"h{a}_{b}" if a == c else f"v{a}_{b}")
    return sorted(edges)


@case(
    "logic_puzzles/slitherlink_puzzle",
    "slitherlink_puzzle.py",
    "Run on the upstream test file test30x20.txt instead of test30x45.txt. The loop is unique.",
)
def slitherlink():
    ns = run("slitherlink_puzzle.py", ('file_name = "test30x45.txt"', 'file_name = "test30x20.txt"'))
    loop = loop_edges(ns)
    ns["model"].add(
        sum(v for (i, j), v in ns["U"].items() if ns["solver"].value(v) or ns["solver"].value(ns["U"][j, i]))
        < len(loop)
    )
    assert cp_model.CpSolver().solve(ns["model"]) == cp_model.INFEASIBLE
    return {"edges": len(loop), "loop": loop}


DRONES = (
    "Run on test5.txt with the depots 1, 13 and 7 and with the length objective, all three commented out upstream; "
)
DRONES += "the original instance is not solved within the upstream time limit."


@case("logic_puzzles/slitherlink_puzzle_drone", "slitherlink_puzzle_Drone.py", DRONES)
def drone():
    ns = run(
        "slitherlink_puzzle_Drone.py",
        ('file_name = "test30x45.txt"', ""),
        ('file_name = "test30x20.txt"', ""),
        ("depot_ids = [1, 32, 17]", ""),
        ("# model.Minimize(", "model.Minimize("),
        upto="for (i, j, dr), v in U.items():\n    if i > j:",
    )
    assert SOLVES[-1][2] == cp_model.OPTIMAL
    return {"objective": ns["solver"].objective_value}


@case("logic_puzzles/slitherlink_puzzle_drone_v2", "slitherlink_puzzle_Drone-V2.py", DRONES)
def drone_v2():
    ns = run(
        "slitherlink_puzzle_Drone-V2.py",
        ('file_name = "test30x45.txt"', ""),
        ('file_name = "test30x20.txt"', ""),
        ("depot_ids = [1, 100, 300]", ""),
        ("# model.minimize(", "model.minimize("),
        upto="for (i, j, dr), v in U.items():\n    if i > j:",
    )
    assert SOLVES[-1][2] == cp_model.OPTIMAL
    return {"objective": ns["solver"].objective_value}


def towers(ns, limit=1000):
    """All solutions of the upstream tower model as rows from the top."""
    n = len(ns["clues"]["top"])
    grids = []
    for values in enumerate_values(SOLVES[-1][0], ns["u"].values(), limit):
        height = dict(zip(ns["grid"].values(), values))
        grids.append([[height[c, r] for c in range(n)] for r in reversed(range(n))])
    return sorted(grids)


@case(
    "logic_puzzles/tower_puzzle", "tower_puzzle.py", "Upstream prints one of the two solutions; both were enumerated."
)
def tower():
    return {"grids": towers(run("tower_puzzle.py", upto="def shades"))}


PUZZLE_5X5 = """
   3  2  1  3  2
3 [1, 2, 5, 3, 4] 2
2 [2, 5, 3, 4, 1] 3
1 [5, 3, 4, 1, 2] 3
3 [3, 4, 1, 2, 5] 1
2 [4, 1, 2, 5, 3] 2
   2  3  3  1  2
"""


@case(
    "logic_puzzles/tower_puzzle_allsolutions",
    "tower_puzzle_allsolutions.py",
    "The upstream code was run on the 3 x 3 puzzle that is commented out upstream and on a new 5 x 5 puzzle; upstream "
    "stops after eleven solutions of its 9 x 9 puzzle.",
)
def tower_all():
    name, end = "tower_puzzle_allsolutions.py", "def shades"
    small = run(name, ('# PUZZLE =\n"""  2  1  2', 'PUZZLE = """  2  1  2'), upto=end)
    grids = {"3x3": towers(small)}
    middle = run(
        name,
        ("clues = parse_skyscrapers(PUZZLE)", "clues = parse_skyscrapers(PUZZLE_5X5)"),
        upto=end,
        PUZZLE_5X5=PUZZLE_5X5,
    )
    assert len(middle["collector"]) == 8
    return grids | {"5x5": towers(middle)}


@case(
    "logic_puzzles/snake_cp",
    "Snake_CP.ipynb",
    "N = 9 instead of 17, for which upstream has no optimality proof; the list of subsolvers was removed.",
)
def snake():
    ns = run("Snake_CP.ipynb", ("N = 17", "N = 9"), ("solver.parameters.subsolvers[:]", "_"), upto="dic[144]")
    assert SOLVES[-1][2] == cp_model.OPTIMAL
    return {"objective": ns["solver"].objective_value}


@case("logic_puzzles/snake_egg", "snake_egg.py")
def snake_egg():
    ns = run("snake_egg.py")
    assert SOLVES[-1][2] == cp_model.OPTIMAL
    return {"objective": ns["solver"].objective_value}


@case(
    "logic_puzzles/snake_egg_modular",
    "snake_egg_modular.py",
    "The first six random pairs with random.seed(0); null marks pairs without a solution. The snake has 21 cells, so "
    "its ends lie on cells of the same chess board colour; this shows without a solver that two pairs have no solution "
    "(CP-SAT needs more than eight minutes for it). The other pairs were solved by the upstream code.",
)
def snake_egg_modular():
    ns = run("snake_egg_modular.py", upto="seen = []")
    arcs = {}
    for _ in range(6):
        st, fn = random.sample(range(1, 37), 2)
        if sum(ns["grid"][st] + ns["grid"][fn]) % 2:
            arcs[f"{st}-{fn}"] = None
        else:
            *_, solver, status = ns["opt_model"](st, fn, 6)
            assert status == cp_model.OPTIMAL
            arcs[f"{st}-{fn}"] = solver.objective_value
    return {"arcs": arcs}


@case(
    "logic_puzzles/pennies",
    "Pennies.py",
    "Best local optimum of ipopt from 80 random starting points (random.seed(0)); from its default point the upstream "
    "run ends at a locally infeasible point.",
    rtol=1e-6,
)
def pennies():
    ns = run("Pennies.py")
    m, solver = ns["instance"], pyo.SolverFactory("ipopt")
    random.seed(0)
    best = float("-inf")
    for _ in range(80):
        for i in m.i:
            m.x[i] = random.uniform(ns["r"], ns["xmax"])
            m.y[i] = random.uniform(ns["r"], ns["ymax"])
        try:
            solver.solve(m)
        except (ValueError, RuntimeError):
            continue
        slack = min(min(m.lim1[k].uslack() for k in m.lim1), min(m.lim2[k].lslack() for k in m.lim2))
        if slack > -1e-3:  # squared millimetres
            best = max(best, pyo.value(m.obj))
    return {"objective": best}


# Chess and board puzzles


@case("chess_and_board_puzzles/board_puzzle", "board-git.ipynb")
def board_puzzle():
    ns = run("board-git.ipynb")
    values = [float(v) for v in re.findall(r"OF=\s+(\S+)", ns["printed"])]
    return {"objective": values[0], "objectives": values}


@case(
    "chess_and_board_puzzles/fill_chess", "fill_chess-Github.ipynb", "Solved without a gap; upstream allows 5 percent."
)
def fill_chess():
    return {"objective": pyo.value(run("fill_chess-Github.ipynb", upto="KOLOR = ")["instance"].obj1)}


@case("chess_and_board_puzzles/half_chess_board", "half_chess_board.ipynb", "Upstream stops after eight solutions.")
def half_chess_board():
    run("half_chess_board.ipynb")
    assert all(status == cp_model.OPTIMAL for *_, status in SOLVES)
    return {"solutions": len(SOLVES)}


@case(
    "chess_and_board_puzzles/knights_tour",
    "Knight tour MILP.ipynb",
    "6 x 6 instead of 8 x 8 cells; weights and costs frozen with random.seed(0) in data/knights_tour.json. The lookup "
    "of crossing moves in a list was replaced by one in a set.",
)
def knights_tour():
    ns = run(
        "Knight tour MILP.ipynb",
        ("n = 64", "n = 36"),
        ("model = AbstractModel()", "CROSSING = {tuple(c) for c in new_ckeck}\nmodel = AbstractModel()"),
        ("if [i, j, a, b] in new_ckeck", "if (i, j, a, b) in CROSSING"),
        upto="#instance.U[4,5].fix(1)",
    )
    instance = ns["instance"]
    data = {"size": 6, "weight": [pyo.value(instance.w[i]) for i in instance.i]}
    save("knights_tour.json", data | {"cost": [[i, j, pyo.value(instance.D[i, j])] for i, j in sorted(ns["allowed"])]})
    return {"objective": pyo.value(instance.obj1), "cells": round(sum(v.value for v in instance.demand.values()))}


@case(
    "chess_and_board_puzzles/n_queens",
    "N-Queen.ipynb",
    "The notebook also prints 15, 18 and 21 queens for the attack limits 3, 4 and 5; these are not tested because the "
    "optimality proofs are slow.",
)
def n_queens():
    ns = run("N-Queen.ipynb", ("range(1, 6)", "range(1, 3)"))
    values = [float(v) for v in re.findall(r"OF = (\S+)", ns["printed"])]
    peaceful, one, *limited, diagonals, independent = values
    assert one == limited[0]
    return {
        "peaceful": peaceful,
        "with_attacks": {str(k): v for k, v in enumerate(limited, 1)},
        "dominating_diagonals": diagonals,
        "dominating_independent": independent,
    }


@case("chess_and_board_puzzles/one_knight_stands", "One_Knight_Stansd_.ipynb")
def one_knight():
    return {"objective": pyo.value(run("One_Knight_Stansd_.ipynb", upto="continue_move = True")["instance"].obj1)}


@case(
    "chess_and_board_puzzles/snake_chess_board",
    "snake_chess_board.ipynb",
    "Every start is checked; upstream skips cells that were the end of an earlier path. A stray cell was removed.",
)
def snake_chess_board():
    ns = run(
        "snake_chess_board.ipynb",
        ("\n\nconnect\n\n", "\n\n"),
        ("explored += finallist", "pass"),
        upto="# Create an 8x8 grid",
    )
    assert {status for *_, status in SOLVES} == {cp_model.OPTIMAL, cp_model.INFEASIBLE}
    return {"starts": sorted(ns["report"])}


@case("chess_and_board_puzzles/vertex_rectangle", "vertex_rectangle.ipynb", "Many colourings exist.")
def vertex_rectangle():
    ns = run("vertex_rectangle.ipynb")
    return {"feasible": "Status = OPTIMAL" in ns["printed"], "rectangles_of_one_colour": 0}


# LinkedIn puzzles


@case("linkedin_puzzles/queens", "Linkedin_CP_Puzzle.ipynb", "The solution is unique.")
def queens():
    ns = run("Linkedin_CP_Puzzle.ipynb")
    cells = list(ns["dic"])
    return {
        "solutions": printed_solutions(ns),
        "queens": sorted(list(cells[c - 1]) for c, v in ns["U"].items() if ns["solver"].value(v)),
    }


@case(
    "linkedin_puzzles/queens_multi_color",
    "Queen_Linkedin_of_multi_color_chess_board_CP.ipynb",
    "Many boards exist; the model checks the rules on its own board and upstream only confirms that one exists.",
)
def queens_multi_color():
    ns = run("Queen_Linkedin_of_multi_color_chess_board_CP.ipynb", upto="cntu = True")
    return {"feasible": SOLVES[0][2] == cp_model.OPTIMAL, "connected_regions": len(ns["colors"]), "queens": 8}


@case("linkedin_puzzles/tango", "TANGO_of_Linkedin_CP_Puzzle.ipynb")
def tango():
    ns = run("TANGO_of_Linkedin_CP_Puzzle.ipynb")
    grid = rows([ns["solver"].value(v) for v in ns["U"].values()], 6)
    return {"solutions": count(ns["model"], ns["U"].values()), "grid": grid}


@case(
    "linkedin_puzzles/zip",
    "ZIP_LInkedin_CP.ipynb",
    "The search over the random seeds starts at 648, the first seed with a solution. All solutions have length 35.",
)
def zip_puzzle():
    ns = run("ZIP_LInkedin_CP.ipynb", ("range(603, 1000)", "range(648, 1000)"))
    assert ns["selected"] == [11, 20, 14, 7, 26, 28, 22, 10]
    expected = {"objective": SOLVES[-1][1].objective_value}
    after = {i: j for (i, j), v in ns["U"].items() if ns["solver"].value(v)}
    path = [11]
    while path[-1] != 10:
        path.append(after[path[-1]])
    return expected | ({"path": path} if is_unique(ns["model"], ns["U"].values()) else {})


@case("linkedin_puzzles/patches", "patches_puzzle_CP_final.py", "Also covers patches_puzzle_CP.py (same model).")
def patches():
    ns = run("patches_puzzle_CP_final.py", upto="def viz(")
    value = ns["solver"].value
    owner = [next(i for i in ns["rects"] if value(ns["x"][c, i])) for c in ns["cells"]]
    ends = [v for i in ns["rects"] for v in (ns["x_st"][i], ns["x_fn"][i], ns["y_st"][i], ns["y_fn"][i])]
    return {"solutions": count(ns["model"], ends), "grid": rows(owner, 8)}


# IBM Ponder This


@case("ibm_ponder_this/alldifferent_january_2024", "callback_CP_IBM_Ponder_this_Challenge_Jan_2024.ipynb")
def january_2024():
    ns = run("callback_CP_IBM_Ponder_this_Challenge_Jan_2024.ipynb")
    numbers = [int(v) for v in re.findall(r"X\d+=(\d+)", ns["printed"])]
    return {"solutions": printed_solutions(ns), "numbers": sorted(rows(numbers, 16))}


@case(
    "ibm_ponder_this/max_army",
    "IBM_max_Army.ipynb",
    "6 x 6 instead of 8 x 8 cells, for which upstream stops at 278 after 30 seconds without a proof.",
)
def max_army():
    run(
        "IBM_max_Army.ipynb",
        ("range(8)", "range(6)"),
        ("range(1, 1 + 64)", "range(1, 1 + 36)"),
        ("max_time_in_seconds = 30.0", "max_time_in_seconds = 600"),
    )
    assert SOLVES[-1][2] == cp_model.OPTIMAL
    return {"objective": SOLVES[-1][1].objective_value}


@case(
    "ibm_ponder_this/composite_sequence_march_2024",
    "Prime_IBM_sequence_March2024.ipynb",
    "Sum and last number of the two sequences printed in the saved output of the notebook.",
    kind="published",
)
def march_2024():
    cells = json.loads((UPSTREAM / "Prime_IBM_sequence_March2024.ipynb").read_text())["cells"]
    text = "".join("".join(o.get("text", "")) for c in cells for o in c.get("outputs", []))
    printed = [json.loads(line) for line in text.splitlines() if line.startswith("[6, ")]
    return {str(len(numbers)): {"sum": sum(numbers), "last": numbers[-1]} for numbers in printed}


# Geometry and packing


@case(
    "geometry_and_packing/no_overlap_2d",
    "2d_no_overlap.ipynb",
    "Run on the sizes saved in a text cell of the notebook. Many placements exist; the area is the sum of the sizes.",
)
def no_overlap_2d():
    notebook = json.loads((UPSTREAM / "2d_no_overlap.ipynb").read_text())
    text = next(t for c in notebook["cells"] if (t := "".join(c["source"])).startswith("{(0, 'l')"))
    ns = run("2d_no_overlap.ipynb", ("Lmax = 20", "data = SAVED\nLmax = 20"), SAVED=ast.literal_eval(text))
    assert SOLVES[-1][2] == cp_model.OPTIMAL
    return {"feasible": True, "covered_area": sum(ns["data"][i, "l"] * ns["data"][i, "w"] for i in ns["rects"])}


@case(
    "geometry_and_packing/shape_placement",
    "shape_placement.ipynb",
    "The first five of the eight shapes on 8 x 8 instead of 20 x 20 cells; upstream has no optimality proof for its "
    "instance (54 uncovered cells after 180 s).",
)
def shape_placement():
    run(
        "shape_placement.ipynb",
        ("nx, ny = 20, 20", "nx, ny = 8, 8"),
        ("KOLORS = [", "shapes = {k: shapes[k] for k in range(1, 6)}\nKOLORS = ["),
    )
    assert SOLVES[-1][2] == cp_model.OPTIMAL
    return {"objective": SOLVES[-1][1].objective_value}


@case(
    "geometry_and_packing/largest_box",
    "Largest_box_CP.ipynb",
    "Points frozen with random.seed(0) in data/largest_box.json.",
)
def largest_box():
    ns = run("Largest_box_CP.ipynb", upto="x1, y1, x2, y2 = ")
    save("largest_box.json", ns["df"][["X", "Y", "v"]].to_numpy().tolist())
    assert SOLVES[-1][2] == cp_model.OPTIMAL
    return {"objective": ns["solver"].objective_value}


@case(
    "geometry_and_packing/biggest_circle",
    "blue-green-points-biggest_circle.ipynb",
    "Points frozen with random.seed(0) in data/biggest_circle.json.",
)
def biggest_circle():
    ns = run("blue-green-points-biggest_circle.ipynb", upto="results.write()")
    save("biggest_circle.json", ns["df"][["x", "y", "c"]].to_numpy().tolist())
    return {"objective": pyo.value(ns["instance"].OF)}


@case(
    "geometry_and_packing/max_points",
    "maxpoints-V2.ipynb",
    "Points frozen with random.seed(0) in data/max_points.json.",
)
def max_points():
    ns = run("maxpoints-V2.ipynb", upto="results.write()")
    save("max_points.json", ns["df"][["x", "y"]].to_numpy().tolist())
    return {"objective": pyo.value(ns["instance"].OF)}


@case(
    "geometry_and_packing/max_distance",
    "MaxDistance-Github-V2.ipynb",
    "Optimal value printed in the saved output (CBC). The graph and its networkx layout are stored in "
    "data/max_distance.json; HiGHS did not finish the upstream model in seven minutes.",
    kind="published",
)
def max_distance():
    ns = run("MaxDistance-Github-V2.ipynb", upto="N = len(G.nodes())")
    save(
        "max_distance.json",
        {
            "position": [[float(v) for v in ns["pos"][n]] for n in ns["G"].nodes()],
            "edges": [list(e) for e in ns["G"].edges()],
        },
    )
    cells = json.loads((UPSTREAM / "MaxDistance-Github-V2.ipynb").read_text())["cells"]
    text = "".join("".join(o.get("text", "")) for c in cells for o in c.get("outputs", []))
    return {"objective": float(re.search(r"feasible\n(\S+)", text).group(1))}


# Pyomo and OR-Tools techniques


@case("techniques/pyomo_on_google_colab", "Pyomo_on_Google_Colab.ipynb")
def google_colab():
    model = run("Pyomo_on_Google_Colab.ipynb", upto="# display solution")["model"]
    return {"objective": model.profit(), "x": model.x(), "y": model.y()}


@case("techniques/pyomo_example", "Pyomo_example_on_Google_Colab.ipynb")
def pyomo_example():
    ns = run("Pyomo_example_on_Google_Colab.ipynb")
    return {"objectives": [float(v) for v in re.findall(r"OF = +(\S+)", ns["printed"])]}


@case(
    "techniques/neos_pyomo",
    "NEOS Pyomo.ipynb",
    "The notebook replaces its first objective by -x1-x2; the missing import of minimize was added and the model was "
    "solved locally instead of on NEOS.",
)
def neos():
    model = run("NEOS Pyomo.ipynb", ("sense=minimize", "sense=pe.minimize"))["model"]
    return {"objective": pyo.value(model.obj), "x1": model.x1.value, "x2": model.x2.value}


@case(
    "techniques/mutable_parameter",
    "mutable prarameter.ipynb",
    "Upstream types mode instead of model.limit and its saved output shows 5 twice; with the name corrected the second "
    "value is 7.",
)
def mutable_parameter():
    ns = run("mutable prarameter.ipynb", ("<= mode)", "<= model.limit)"))
    return {"objectives": [float(v) for v in re.findall(r"OF= +(\S+)", ns["printed"])]}


@case("techniques/xij_pyomo", "Xij_Pyomo.ipynb", "Many optimal solutions.")
def xij_pyomo():
    return {"objective": pyo.value(run("Xij_Pyomo.ipynb", upto="instance.display()")["instance"].obj1)}


@case("techniques/xij_cp", "Xij_cp.ipynb", "Many solutions; only the number of ones is compared.")
def xij_cp():
    return {"ones": len(re.findall(r"x_\d+_\d+ = 1", run("Xij_cp.ipynb")["printed"]))}


@case(
    "techniques/pyomo_dae",
    "Pyomo_dae.ipynb",
    "Temperatures at t = 0.2, 1. Upstream leaves dT/dr = 0 at r = 0 without a link to T, so that the planar and the "
    "cylindrical system have free temperatures; the difference quotient at r = 0 was added to all three models. The "
    "planar model uses forward differences upstream, which leave more values free, and was given the other scheme.",
)
def pyomo_dae():
    models = []

    class Results:
        def write(self):
            pass

    class Keep:
        def solve(self, m):
            first = sorted(m.r)[1]
            m.link = pyo.Constraint(m.t, rule=lambda m, t: m.dTdr[t, 0] == (m.T[t, first] - m.T[t, 0]) / first)
            m.zero = pyo.Objective(expr=0)
            LocalSolver().solve(m)
            models.append(m)
            return Results()

    scheme = "TransformationFactory('dae.finite_difference').apply_to(m, "
    run(
        "Pyomo_dae.ipynb",
        ("SolverFactory('ipopt', executable='/content/ipopt')", "KEEP"),
        (
            scheme + "nfe=50, scheme='FORWARD')",
            scheme + "nfe=20, wrt=m.r, scheme='CENTRAL')\n" + scheme + "nfe=50, wrt=m.t, scheme='BACKWARD')",
        ),
        KEEP=Keep(),
    )
    assert len(models) == 3
    expected = {}
    for name, m in zip(("planar", "cylindrical", "spherical"), models):
        t, r = sorted(m.t), sorted(m.r)
        expected[name] = {f"{t[a]:g}": [m.T[t[a], r[b]].value for b in (0, 5, 10, 15)] for a in (5, 25)}
    return expected


@case(
    "techniques/multiple_instances",
    "multiple_instances.py",
    "Upstream starts two MPI processes; its code was run once per rank with a stand-in for mpi4py.",
)
def multiple_instances():
    objectives = []
    for rank in (0, 1):
        comm = MagicMock()
        comm.COMM_WORLD.Get_rank.return_value, comm.COMM_WORLD.Get_size.return_value = rank, 2
        model = run("multiple_instances.py", ("from mpi4py import MPI", ""), MPI=comm)["model"]
        objectives.append(pyo.value(model.obj))
    return {"objectives": objectives}


@case("techniques/simple_cp", "simple_CP.py")
def simple_cp():
    ns = run("simple_CP.py")
    counts = [int(v) for v in re.findall(r"Number of solutions found: (\d+)", ns["printed"])]
    pairs = {tuple(int(v) for v in pair) for pair in re.findall(r"x=(\d+) y=(\d+)", ns["printed"])}
    return {"objective": SOLVES[0][1].objective_value, "solutions": counts[0], "pairs": sorted(pairs)}


@case("techniques/seven_seen", "7seenPyomo.ipynb")
def seven_seen():
    return {"objective": pyo.value(run("7seenPyomo.ipynb", upto="KOLOR = ")["instance"].obj)}


# Models that the upstream README does not list


@case("unlisted/balanced_academic", "balanced_academic.py")
def balanced_academic():
    ns = run("balanced_academic.py")
    save("balanced_academic.json", {"credit": ns["credit"], "before": [list(pair) for pair in ns["prereq"]]})
    assert SOLVES[-1][2] == cp_model.OPTIMAL
    return {"objective": ns["solver"].objective_value}


@case(
    "unlisted/concert",
    "concert.py",
    "CP-SAT did not prove optimality of the upstream model in ten minutes. The no-overlap constraint of each hall was "
    "replaced by the equivalent rows that allow one concert at every start time.",
)
def concert():
    cliques = (
        "for t in set(data['start']):\n"
        "        model.add_at_most_one([v for (c, hh), v in assign.items() if h == hh "
        "and data['start'][c] <= t < data['end'][c]])"
    )
    ns = run("concert.py", ("model.add_no_overlap(expr_intervals)", cliques))
    save("concert.json", {k: ns["data"][k] for k in ("start", "end", "price", "requirement", "capacity")})
    assert SOLVES[-1][2] == cp_model.OPTIMAL
    return {"objective": ns["solver"].objective_value}


@case("unlisted/cyrus_cp", "cyrus_cp.py", "The distances are the shortest paths of the first stage.")
def cyrus():
    ns = run("cyrus_cp.py")
    assert SOLVES[-1][2] == cp_model.OPTIMAL
    distances = {f"{i}-{j}": d for (i, j), d in sorted(ns["global_dist"].items()) if i < j}
    return {"objective": ns["solver"].objective_value, "distances": distances}


@case("unlisted/inventory", "inventory.py")
def inventory():
    return {"objective": run("inventory.py")["solver"].objective_value}


@case(
    "unlisted/nurikabe_cp", "Nurikabe_CP.py", "Unfinished upstream: only the assignment of cells to areas is modelled."
)
def nurikabe():
    ns = run("Nurikabe_CP.py")
    assert SOLVES[-1][2] == cp_model.OPTIMAL
    return {"assigned_cells": sum(ns["solver"].value(v) for v in ns["assign"].values())}


@case(
    "unlisted/pmu_cp",
    "PMU_CP.py",
    "The networks of case_list with at most 1000 buses, stored in data/pmu_cases.json. Each entry is the number of "
    "buses and of units.",
)
def pmu():
    ns = run(
        "PMU_CP.py",
        ("in case_list:", "in CHOSEN:"),
        ("def plot_placement", "CHOSEN = CHOOSE(case_list)\ndef plot_placement"),
        CHOOSE=lambda cases: [c for c in cases if len({b for line in c for b in line}) <= 1000],
    )
    cases = [sorted({(min(i, j), max(i, j)) for i, j in case}) for case in ns["CHOSEN"]]
    save("pmu_cases.json", cases)
    assert all(status == cp_model.OPTIMAL for *_, status in SOLVES)
    found = re.findall(r"Buses (\d+) OF =  (\d+)", ns["printed"])
    return {"units": [[int(buses), int(units)] for buses, units in found]}


@case("unlisted/rehearsal", "rehearsal.py")
def rehearsal():
    ns = run("rehearsal.py")
    assert SOLVES[-1][2] == cp_model.OPTIMAL
    return {"objective": ns["solver"].objective_value}


@case("unlisted/sp_interdict", "sp_interdict.py")
def sp_interdict():
    ns = run("sp_interdict.py")
    pairs = re.findall(r"Total cost = (\S+) \(primal\) (\S+) \(dual\)", ns["printed"])
    return {str(k): {"primal": float(primal), "dual": float(dual)} for k, (primal, dual) in enumerate(pairs)}


def main():
    path = ROOT / "oracle" / "expected_b.json"
    for model in sys.argv[1:] or CASES:
        function, source, note, kind, tolerances = CASES[model]
        entry = {"source": source, "kind": kind}
        if note:
            entry["note"] = note
        expected = json.loads(json.dumps(function()))
        known = json.loads(path.read_text()) if path.exists() else {}
        known[f"models/{model}.py"] = entry | tolerances | {"expected": expected}
        print(model, str(expected)[:150], flush=True)
        ordered = sorted(known, key=[f"models/{m}.py" for m in CASES].index)
        path.write_text(json.dumps({m: known[m] for m in ordered}, indent=1) + "\n")


if __name__ == "__main__":
    main()
