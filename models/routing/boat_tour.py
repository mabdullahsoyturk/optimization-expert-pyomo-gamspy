"""Buying boats for a tour operator, a small integer program (BoatTour.ipynb)."""

import gamspy as gp

BOATS = {  # cost, seats, benefit
    "SpeedHawk": (6, 3, 70),
    "Silverbird": (7, 5, 80),
    "Catman": (5, 2, 50),
    "Classy": (9, 6, 110),
}
BUDGET, MIN_BOATS, MIN_SEATS = 420, 50, 200


def solve():
    m = gp.Container()
    i = gp.Set(m, "i", records=list(BOATS), description="boat types")
    cost = gp.Parameter(m, "cost", domain=i, records=[(b, v[0]) for b, v in BOATS.items()])
    seats = gp.Parameter(m, "seats", domain=i, records=[(b, v[1]) for b, v in BOATS.items()])
    benefit = gp.Parameter(m, "benefit", domain=i, records=[(b, v[2]) for b, v in BOATS.items()])
    number = gp.Variable(m, "number", type="integer", domain=i, description="boats bought")
    number.up[i] = 50

    budget = gp.Equation(m, "budget")
    budget[...] = gp.Sum(i, cost[i] * number[i]) <= BUDGET
    min_boats = gp.Equation(m, "min_boats")
    min_boats[...] = gp.Sum(i, number[i]) >= MIN_BOATS
    supplier = gp.Equation(m, "supplier", description="as many boats from the first as from the second supplier")
    supplier[...] = number["SpeedHawk"] + number["Silverbird"] == number["Catman"] + number["Classy"]
    min_seats = gp.Equation(m, "min_seats")
    min_seats[...] = gp.Sum(i, seats[i] * number[i]) >= MIN_SEATS

    model = gp.Model(
        m,
        "boats",
        equations=m.getEquations(),
        problem="MIP",
        sense="max",
        objective=gp.Sum(i, benefit[i] * number[i]),
    )
    model.solve(options=gp.Options(relative_optimality_gap=0))
    assert model.status == gp.ModelStatus.OptimalGlobal
    return {"objective": model.objective_value, "number": number.toDict()}


if __name__ == "__main__":
    print(solve())
