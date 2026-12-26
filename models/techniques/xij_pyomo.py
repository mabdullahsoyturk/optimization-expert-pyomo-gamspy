"""Variables over pairs i, j without the diagonal, continuous version (Xij_Pyomo.ipynb)."""

import gamspy as gp


def solve():
    m = gp.Container()
    i = gp.Set(m, "i", records=range(1, 11))
    j = gp.Alias(m, "j", i)
    x = gp.Variable(m, "x", "positive", [i, j])
    x.up[i, j] = 1
    off_diagonal = gp.Sum(gp.Domain(i, j).where[~i.sameAs(j)], x[i, j])
    three = gp.Equation(m, "three")
    three[...] = off_diagonal == 3
    pairs = gp.Model(m, "pairs", equations=[three], problem="LP", sense=gp.Sense.MIN, objective=off_diagonal)
    pairs.solve()
    assert pairs.status == gp.ModelStatus.OptimalGlobal
    return {"objective": pairs.objective_value}


if __name__ == "__main__":
    print(solve())
