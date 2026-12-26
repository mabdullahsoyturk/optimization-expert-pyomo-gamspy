"""Reference values of the supply chain models: python oracle/a_supply_chain.py <upstream checkout> [model ...]"""

import pandas as pd
from a_harness import case, data, main, optimal, run


@case(
    "supply_chain/covering_tour",
    "CSP-git-V1.ipynb",
    "The points are the ones printed in the notebook. The saved run has a gap of 5 percent and prints no objective.",
)
def covering_tour():
    points = pd.DataFrame(data("supply_chain/covering_tour.json")["points"], columns=["x", "y"])
    space = run("CSP-git-V1.ipynb", [0, 3, 4, 5], inject={3: {"df": points}})
    return {"objective": float(space["value"](space["instance"].obj))}


@case(
    "supply_chain/farmer",
    "Farmer_CP_V1.ipynb",
    "Feasibility problem. The solution is not unique (CP-SAT and the port return different ones), so only its size is"
    " compared.",
)
def farmer():
    space = run("Farmer_CP_V1.ipynb", [1, 5, 6, 7, 8, 9])
    optimal()
    chosen = [s for (_, _, s), v in space["selected"].items() if space["solver"].BooleanValue(v)]
    return {"feasible": True, "count": len(chosen), "area": sum(space["sources"][s] for s in chosen)}


@case(
    "supply_chain/bilevel",
    "bilevel-github-single-bilevel-multi-EX2.ipynb",
    "The notebook prints -12 for the condition with the wrong sign. `objective_correct_sign` is the same notebook "
    "with the sign of the objective gradient in the stationarity condition changed. Both are local solutions of "
    "ipopt; -2 is also what follows by hand, because the lower level gives y = 3 - x for x >= 2.",
)
def bilevel():
    space = run("bilevel-github-single-bilevel-multi-EX2.ipynb", [1, 9])
    wrong = space["value"](space["instance"].obj)
    patch = ("model.lagrange = Constraint(expr=-1", "model.lagrange = Constraint(expr=1")
    space = run("bilevel-github-single-bilevel-multi-EX2.ipynb", [1, 9], [patch])
    return {"objective": round(wrong, 4), "objective_correct_sign": round(space["value"](space["instance"].obj), 4)}


@case("supply_chain/gerrymandering", "Final_Gerrymandering_CP.ipynb", "Feasibility problem with many solutions.")
def gerrymandering():
    run("Final_Gerrymandering_CP.ipynb", [2, 4, 5, 7])
    optimal()
    return {"feasible": True, "regions_won": 3, "region_sizes": [10] * 5}


@case(
    "supply_chain/yield_selection",
    "yield.ipynb",
    "Values drawn with random seed 0. The notebook reaches 100 with other values.",
)
def yield_selection():
    value = dict(enumerate(data("supply_chain/yield_selection.json")["value"], 1))
    space = run("yield.ipynb", [1, 3, 4, 5], inject={3: {"V": value, "N": len(value)}})
    return {"objective": round(space["value"](space["instance"].obj1), 6)}


if __name__ == "__main__":
    main()
