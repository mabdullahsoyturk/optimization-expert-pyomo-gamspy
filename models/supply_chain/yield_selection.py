"""Selecting items of similar value (yield.ipynb).

The total value is maximized up to 100, and no selected item may be worth more than the smallest selected one divided by
0.7. The random values of the notebook are frozen in the data file.
"""

import json
from pathlib import Path

import gamspy as gp

DATA = Path(__file__).resolve().parents[2] / "data" / "supply_chain" / "yield_selection.json"
RATIO, MAX_TOTAL = 0.7, 100


def solve():
    values = json.loads(DATA.read_text())["value"]
    m = gp.Container()
    i = gp.Set(m, "i", records=range(1, len(values) + 1), description="items")
    value = gp.Parameter(m, "value", domain=i, records=[(k + 1, v) for k, v in enumerate(values)])
    big = max(values)
    select = gp.Variable(m, "select", type="binary", domain=i)
    is_smallest = gp.Variable(m, "is_smallest", type="binary", domain=i)
    smallest = gp.Variable(m, "smallest", type="positive", description="smallest selected value")
    smallest.up[...] = 10

    ratio = gp.Equation(m, "ratio", domain=i)
    ratio[i] = smallest >= RATIO * value[i] * select[i]
    at_most = gp.Equation(m, "at_most", domain=i)
    at_most[i] = smallest <= value[i] * select[i] + big * (1 - select[i])
    equal_1 = gp.Equation(m, "equal_1", domain=i)
    equal_1[i] = smallest - value[i] * is_smallest[i] <= big * (1 - is_smallest[i])
    equal_2 = gp.Equation(m, "equal_2", domain=i)
    equal_2[i] = value[i] * is_smallest[i] - smallest <= big * (1 - is_smallest[i])
    one = gp.Equation(m, "one")
    one[...] = gp.Sum(i, is_smallest[i]) >= 1
    selected = gp.Equation(m, "selected", domain=i)
    selected[i] = select[i] >= is_smallest[i]
    limit = gp.Equation(m, "limit")
    limit[...] = gp.Sum(i, value[i] * select[i]) <= MAX_TOTAL

    model = gp.Model(
        m,
        "yield_model",
        equations=m.getEquations(),
        problem="MIP",
        sense="max",
        objective=gp.Sum(i, value[i] * select[i]),
    )
    model.solve(options=gp.Options(relative_optimality_gap=0))
    assert model.status == gp.ModelStatus.OptimalGlobal
    chosen = [int(k) for k, v in select.toDict().items() if v > 0.5]
    return {"objective": round(model.objective_value, 6), "items": chosen, "smallest": smallest.toValue()}


if __name__ == "__main__":
    print(solve())
