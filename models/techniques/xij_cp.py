"""Variables over pairs i, j without the diagonal, integer version (Xij_cp.ipynb)."""

import gamspy as gp


def solve():
    m = gp.Container()
    i = gp.Set(m, "i", records=range(10))
    j = gp.Alias(m, "j", i)
    x = gp.Variable(m, "x", "binary", [i, j])
    three = gp.Equation(m, "three")
    three[...] = gp.Sum(gp.Domain(i, j).where[~i.sameAs(j)], x[i, j]) == 3
    pairs = gp.Model(m, "pairs", equations=[three], problem="MIP", sense=gp.Sense.FEASIBILITY)
    pairs.solve()
    assert pairs.status == gp.ModelStatus.OptimalGlobal
    return {"ones": sum(level > 0.5 for level in x.toDict().values())}


if __name__ == "__main__":
    print(solve())
