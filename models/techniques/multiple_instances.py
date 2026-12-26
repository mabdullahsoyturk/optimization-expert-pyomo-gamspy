"""Two variants of a model, one of them with a fixed variable (multiple_instances.py).

Upstream solves the variants in two MPI processes; here they are solved one after the other.
"""

import gamspy as gp


def solve():
    m = gp.Container()
    n = gp.Set(m, "n", records=range(1, 5))
    x = gp.Variable(m, "x", "binary", n)
    total = gp.Variable(m, "total")
    count = gp.Equation(m, "count")
    count[...] = total == gp.Sum(n, x[n])
    ones = gp.Model(m, "ones", equations=[count], problem="MIP", sense=gp.Sense.MIN, objective=total)
    objectives = []
    for rank in (0, 1):
        x.lo["1"] = rank
        ones.solve()
        assert ones.status == gp.ModelStatus.OptimalGlobal
        objectives.append(ones.objective_value)
    return {"objectives": objectives}


if __name__ == "__main__":
    print(solve())
