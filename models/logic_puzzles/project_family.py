"""Ages of the children in two families, all solutions (Project_Family_Advanced_CP.ipynb).

Each age is chosen by a binary, which linearizes the squares and the all-different constraints. The text of the
puzzle says all children are under ten; upstream allows an age of 10, and that is kept.
"""

import gamspy as gp
from _pool import all_solutions


def solve():
    m = gp.Container()
    a = gp.Set(m, "a", records=range(11), description="possible ages")
    f = gp.Set(m, "f", records=["F1", "F2"], description="families")
    s = gp.Set(m, "s", records=["b", "g"], description="boys and girls")
    k = gp.Set(m, "k", records=["k0", "k1", "k2"], description="children by age")
    y = gp.Variable(m, "y", "binary", [f, s, k, a], description="child (f, s, k) has age a")
    sign = gp.Parameter(m, "sign", domain=s, records=[("b", 1), ("g", -1)])

    def age(f, s, k):
        return gp.Sum(a, a.val * y[f, s, k, a])

    one_age = gp.Equation(m, "one_age", domain=[f, s, k])
    one_age[f, s, k] = gp.Sum(a, y[f, s, k, a]) == 1
    all_different = gp.Equation(m, "all_different", domain=[f, a])
    all_different[f, a] = gp.Sum((s, k), y[f, s, k, a]) <= 1
    total = gp.Equation(m, "total")
    total[...] = gp.Sum((f, s, k, a), a.val * y[f, s, k, a]) == 60
    ascending = gp.Equation(m, "ascending", domain=[f, s, k])
    ascending[f, s, k].where[~k.last] = age(f, s, k) <= age(f, s, k.lead(1))
    girl_is_youngest = gp.Equation(m, "girl_is_youngest", domain=[s, k])
    girl_is_youngest[s, k] = age("F2", "g", "k0") <= age("F2", s, k)
    equal_sums = gp.Equation(m, "equal_sums", domain=f)
    equal_sums[f] = gp.Sum((s, k, a), sign[s] * a.val * y[f, s, k, a]) == 0
    equal_squares = gp.Equation(m, "equal_squares", domain=f)
    equal_squares[f] = gp.Sum((s, k, a), sign[s] * a.val * a.val * y[f, s, k, a]) == 0
    y.fx["F1", "g", "k0", "0"] = 1

    family = gp.Model(m, "family", equations=m.getEquations(), problem="MIP", sense=gp.Sense.FEASIBILITY)
    ages = []
    for solution in all_solutions(family, y):
        found = {key[:3]: int(key[3]) for key, level in solution["y"].items() if level > 0.5}
        ages.append([found[g, b, c] for g in ("F1", "F2") for b in "bg" for c in ("k0", "k1", "k2")])
    return {"solutions": len(ages), "ages": sorted(ages)}


if __name__ == "__main__":
    print(solve())
