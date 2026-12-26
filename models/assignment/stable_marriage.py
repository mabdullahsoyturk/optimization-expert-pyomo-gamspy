"""Stable matching with the largest total satisfaction (stable_marriage_CP.ipynb).

Ranks run from 1 (worst) to 5 (best) and are the ones printed by the notebook, which shuffles them at random. If a pair
is matched, nobody the man or the woman prefers to the partner may be matched worse than with them.
"""

import gamspy as gp

MEN = ["Adam", "Bob", "Charlie", "Dave", "Edgar"]
WOMEN = ["Alice", "Barbara", "Claire", "Doris", "Elsie"]
MEN_RANK_WOMEN = [[4, 3, 2, 1, 5], [4, 1, 3, 2, 5], [5, 3, 2, 4, 1], [1, 5, 4, 3, 2], [5, 1, 2, 4, 3]]
WOMEN_RANK_MEN = [[4, 1, 3, 2, 5], [5, 3, 2, 4, 1], [5, 1, 2, 4, 3], [1, 5, 4, 3, 2], [4, 3, 2, 1, 5]]


def solve():
    m = gp.Container()
    i = gp.Set(m, "i", records=MEN, description="men")
    w = gp.Set(m, "w", records=WOMEN, description="women")
    i2, w2 = gp.Alias(m, "i2", i), gp.Alias(m, "w2", w)
    of_man = gp.Parameter(
        m,
        "of_man",
        domain=[i, w],
        records=[(a, b, MEN_RANK_WOMEN[p][q]) for p, a in enumerate(MEN) for q, b in enumerate(WOMEN)],
    )
    of_woman = gp.Parameter(
        m,
        "of_woman",
        domain=[i, w],
        records=[(a, b, WOMEN_RANK_MEN[q][p]) for p, a in enumerate(MEN) for q, b in enumerate(WOMEN)],
    )
    match = gp.Variable(m, "match", type="binary", domain=[i, w])
    one_wife = gp.Equation(m, "one_wife", domain=i)
    one_wife[i] = gp.Sum(w, match[i, w]) == 1
    one_husband = gp.Equation(m, "one_husband", domain=w)
    one_husband[w] = gp.Sum(i, match[i, w]) == 1
    stable_man = gp.Equation(m, "stable_man", domain=[i, w, w], description="w2 does not prefer i to her husband")
    stable_man[i, w, w2].where[of_man[i, w2] > of_man[i, w]] = of_woman[i, w2] * match[i, w] <= gp.Sum(
        i2.where[~i2.sameAs(i)], of_woman[i2, w2] * match[i2, w2]
    )
    stable_woman = gp.Equation(m, "stable_woman", domain=[i, w, i], description="i2 does not prefer w to his wife")
    stable_woman[i, w, i2].where[of_woman[i2, w] > of_woman[i, w]] = of_man[i2, w] * match[i, w] <= gp.Sum(
        w2.where[~w2.sameAs(w)], of_man[i2, w2] * match[i2, w2]
    )
    model = gp.Model(
        m,
        "marriage",
        equations=m.getEquations(),
        problem="MIP",
        sense="max",
        objective=gp.Sum([i, w], (of_man[i, w] + of_woman[i, w]) * match[i, w]),
    )
    model.solve(options=gp.Options(relative_optimality_gap=0))
    assert model.status == gp.ModelStatus.OptimalGlobal
    return {
        "objective": round(model.objective_value, 6),
        "pairs": {a: b for (a, b), v in match.toDict().items() if v > 0.5},
    }


if __name__ == "__main__":
    print(solve())
