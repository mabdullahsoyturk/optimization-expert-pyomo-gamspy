"""Two-stage planning of the seat classes of an aircraft (Airliner-twostage.ipynb).

First stage: seats per class. Second stage: seats sold per demand scenario. The notebook reads probabilities, prices and
seat sizes from a file but leaves the three model parameters at 1. The objective of that model is returned as
`objective`, the one with the data as `objective_with_data`.
"""

import gamspy as gp

SPACE = 200
CLASSES = {"First": (2.0, 1600), "Business": (1.5, 1100), "Economy": (1.0, 500)}  # space per seat, price
SCENARIOS = {  # probability, demand per class
    "S1": (0.15, 25, 60, 210),
    "S2": (0.30, 12, 30, 170),
    "S3": (0.30, 5, 9, 150),
    "S4": (0.15, 7, 20, 120),
    "S5": (0.10, 20, 18, 160),
}


def solve():
    m = gp.Container()
    c = gp.Set(m, "c", records=list(CLASSES), description="seat classes")
    s = gp.Set(m, "s", records=list(SCENARIOS), description="demand scenarios")
    size = gp.Parameter(m, "size", domain=c)
    price = gp.Parameter(m, "price", domain=c)
    prob = gp.Parameter(m, "prob", domain=s)
    demand = gp.Parameter(
        m,
        "demand",
        domain=[s, c],
        records=[(k, a, v[q + 1]) for k, v in SCENARIOS.items() for q, a in enumerate(CLASSES)],
    )
    seats = gp.Variable(m, "seats", type="integer", domain=c)
    seats.up[c] = SPACE
    sold = gp.Variable(m, "sold", type="integer", domain=[s, c])
    sold.up[s, c] = demand[s, c]

    space = gp.Equation(m, "space")
    space[...] = gp.Sum(c, size[c] * seats[c]) <= SPACE
    available = gp.Equation(m, "available", domain=[s, c])
    available[s, c] = sold[s, c] <= seats[c]
    model = gp.Model(
        m,
        "airline",
        equations=m.getEquations(),
        problem="MIP",
        sense="max",
        objective=gp.Sum([s, c], prob[s] * price[c] * sold[s, c]),
    )

    def run():
        model.solve(options=gp.Options(relative_optimality_gap=0))
        assert model.status == gp.ModelStatus.OptimalGlobal
        return round(model.objective_value, 6), seats.toDict()

    size[c], price[c], prob[s] = 1, 1, 1
    objective, plan = run()
    size.setRecords([(k, v[0]) for k, v in CLASSES.items()])
    price.setRecords([(k, v[1]) for k, v in CLASSES.items()])
    prob.setRecords([(k, v[0]) for k, v in SCENARIOS.items()])
    with_data, plan_with_data = run()
    return {"objective": objective, "seats": plan, "objective_with_data": with_data, "seats_with_data": plan_with_data}


if __name__ == "__main__":
    print(solve())
