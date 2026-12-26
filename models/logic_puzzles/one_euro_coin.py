"""All ways to pay one euro with coins, enumerated with a solution pool (1EuroCoin.ipynb)."""

import gamspy as gp
from _pool import all_solutions

CENTS = [1, 2, 5, 10, 20, 50, 100]


def solve():
    m = gp.Container()
    i = gp.Set(m, "i", records=CENTS, description="coins by value in cents")
    x = gp.Variable(m, "x", "integer", i, description="number of coins")
    x.up[i] = gp.math.floor(100 / i.val)
    pay = gp.Equation(m, "pay")
    pay[...] = gp.Sum(i, i.val * x[i]) == 100
    coins = gp.Model(m, "coins", equations=[pay], problem="MIP", sense=gp.Sense.FEASIBILITY)
    solutions = all_solutions(coins, x)
    distinct = {tuple(round(s["x"].get((str(v),), 0)) for v in CENTS) for s in solutions}
    assert all(sum(a * b for a, b in zip(s, CENTS)) == 100 for s in distinct)
    return {"solutions": len(distinct)}


if __name__ == "__main__":
    print(solve())
