"""One pizza: choose the ingredients that please most customers (Pizza.ipynb).

The likes and dislikes are random upstream; one instance is stored in data/pizza.json.
"""

import json
from pathlib import Path

import gamspy as gp

DATA = Path(__file__).resolve().parents[2] / "data" / "pizza.json"


def solve():
    customers = json.loads(DATA.read_text())
    m = gp.Container()
    e = gp.Set(m, "e", records=[f"e{k}" for k in range(20)], description="ingredients")
    c = gp.Set(m, "c", records=[f"c{k}" for k in range(len(customers))], description="customers")
    likes = gp.Set(
        m, "likes", domain=[c, e], records=[(f"c{k}", f"e{x}") for k, d in enumerate(customers) for x in d["L"]]
    )
    dislikes = gp.Set(
        m, "dislikes", domain=[c, e], records=[(f"c{k}", f"e{x}") for k, d in enumerate(customers) for x in d["D"]]
    )
    use = gp.Variable(m, "use", "binary", e)
    happy = gp.Variable(m, "happy", "binary", c)
    needs = gp.Equation(m, "needs", domain=[c, e])
    needs[likes[c, e]] = happy[c] <= use[e]
    avoids = gp.Equation(m, "avoids", domain=[c, e])
    avoids[dislikes[c, e]] = happy[c] <= 1 - use[e]
    pizza = gp.Model(
        m, "pizza", equations=m.getEquations(), problem="MIP", sense=gp.Sense.MAX, objective=gp.Sum(c, happy[c])
    )
    pizza.solve(options=gp.Options(relative_optimality_gap=0))
    assert pizza.status == gp.ModelStatus.OptimalGlobal
    return {"objective": pizza.objective_value, "ingredients": [k for k, v in use.toDict().items() if v > 0.5]}


if __name__ == "__main__":
    print(solve())
