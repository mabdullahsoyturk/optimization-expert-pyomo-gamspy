"""Longest common subsequence of two strings (LCS-git.ipynb)."""

import gamspy as gp

S1 = "AGCTAGCTAGCATGAG"
S2 = "AGCTAGCAGTACGAGC"


def solve():
    m = gp.Container()
    i = gp.Set(m, "i", records=range(1, len(S1) + 1), description="positions in the first string")
    j = gp.Set(m, "j", records=range(1, len(S2) + 1), description="positions in the second string")
    i2 = gp.Alias(m, "i2", i)
    match = gp.Set(
        m,
        "match",
        domain=[i, j],
        records=[(a, b) for a, p in enumerate(S1, 1) for b, q in enumerate(S2, 1) if p == q],
        description="equal letters",
    )
    x = gp.Variable(m, "x", "binary", [i, j], description="letter i is matched with letter j")
    big_m = len(S1) + len(S2)

    once_in_first = gp.Equation(m, "once_in_first", domain=i)
    once_in_first[i] = gp.Sum(match[i, j], x[i, j]) <= 1
    once_in_second = gp.Equation(m, "once_in_second", domain=j)
    once_in_second[j] = gp.Sum(match[i, j], x[i, j]) <= 1
    same_order = gp.Equation(m, "same_order", domain=[i, i2])
    same_order[i, i2].where[i2.val > i.val] = gp.Sum(match[i, j], j.val * x[i, j]) <= gp.Sum(
        match[i2, j], j.val * x[i2, j]
    ) + big_m * (1 - gp.Sum(match[i2, j], x[i2, j]))

    lcs = gp.Model(
        m, "lcs", equations=m.getEquations(), problem="MIP", sense=gp.Sense.MAX, objective=gp.Sum(match, x[match])
    )
    lcs.solve(options=gp.Options(relative_optimality_gap=0))
    assert lcs.status == gp.ModelStatus.OptimalGlobal
    pairs = sorted((int(a), int(b)) for (a, b), level in x.toDict().items() if level > 0.5)
    assert [b for _, b in pairs] == sorted(b for _, b in pairs)
    return {"objective": lcs.objective_value, "subsequence": "".join(S1[a - 1] for a, _ in pairs)}


if __name__ == "__main__":
    print(solve())
