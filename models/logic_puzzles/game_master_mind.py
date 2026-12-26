"""Number Mind (Project Euler 185): find a number from the count of correct digits (game_Master_Mind_CP_Pyomo.ipynb).

The notebook has a MILP and a CP-SAT model; the solution is unique. The big-M rows of the MILP that detect a right digit
are replaced by a binary per position and digit.
"""

import gamspy as gp

GUESSES = {
    "5616185650518293": 2,
    "3847439647293047": 1,
    "5855462940810587": 3,
    "9742855507068353": 3,
    "4296849643607543": 3,
    "3174248439465858": 1,
    "4513559094146117": 2,
    "7890971548908067": 3,
    "8157356344118483": 1,
    "2615250744386899": 2,
    "8690095851526254": 3,
    "6375711915077050": 1,
    "6913859173121360": 1,
    "6442889055042768": 2,
    "2321386104303845": 0,
    "2326509471271448": 2,
    "5251583379644322": 2,
    "1748270476758276": 3,
    "4895722652190306": 1,
    "3041631117224635": 3,
    "1841236454324589": 3,
    "2659862637316867": 2,
}


def solve():
    m = gp.Container()
    i = gp.Set(m, "i", records=[f"p{k}" for k in range(1, 17)], description="positions")
    r = gp.Set(m, "r", records=[f"g{k}" for k in range(1, len(GUESSES) + 1)], description="guesses")
    digit = gp.Parameter(
        m,
        "digit",
        domain=[r, i],
        records=[(f"g{a}", f"p{b}", int(d)) for a, g in enumerate(GUESSES, 1) for b, d in enumerate(g, 1)],
    )
    correct = gp.Parameter(m, "correct", domain=r, records=[(f"g{a}", n) for a, n in enumerate(GUESSES.values(), 1)])

    d = gp.Set(m, "d", records=range(10), description="digits")

    v = gp.Variable(m, "v", "integer", i, description="secret digit")
    is_digit = gp.Variable(m, "is_digit", "binary", [i, d])
    hit = gp.Variable(m, "hit", "binary", [i, r], description="guess r is right in position i")
    v.up[i] = 9

    one_digit = gp.Equation(m, "one_digit", domain=i)
    one_digit[i] = gp.Sum(d, is_digit[i, d]) == 1
    value = gp.Equation(m, "value", domain=i)
    value[i] = v[i] == gp.Sum(d, d.val * is_digit[i, d])
    right = gp.Equation(m, "right", domain=[i, r])
    right[i, r] = hit[i, r] == gp.Sum(d.where[d.val == digit[r, i]], is_digit[i, d])
    score = gp.Equation(m, "score", domain=r)
    score[r] = gp.Sum(i, hit[i, r]) == correct[r]

    mind = gp.Model(m, "mind", equations=m.getEquations(), problem="MIP", sense=gp.Sense.MIN, objective=gp.Sum(i, v[i]))
    mind.solve(options=gp.Options(relative_optimality_gap=0, threads=2))
    assert mind.status == gp.ModelStatus.OptimalGlobal
    return {"objective": mind.objective_value, "digits": [round(d) for d in v.toDict().values()]}


if __name__ == "__main__":
    print(solve())
