"""Queens on a chess board: peaceful, with limited attacks, and dominating (N-Queen.ipynb).

The big-M of the attack limit is the number of cells that attack the cell instead of 64. Upstream uses
limits up to 5; the proofs for 3, 4 and 5 take minutes, so only 1 and 2 are the default here.
"""

import gamspy as gp


def solve(size=8, attack_limits=(1, 2)):
    m = gp.Container()
    i = gp.Set(m, "i", records=range(1, size + 1), description="rows and columns")
    j, a, b = gp.Alias(m, "j", i), gp.Alias(m, "a", i), gp.Alias(m, "b", i)
    up = gp.Set(m, "up", domain=[i, j, a, b], description="other cell on the same rising diagonal")
    up[i, j, a, b] = (b.val - j.val == a.val - i.val) & (a.val != i.val)
    down = gp.Set(m, "down", domain=[i, j, a, b], description="other cell on the same falling diagonal")
    down[i, j, a, b] = (b.val - j.val == i.val - a.val) & (a.val != i.val)
    limit = gp.Parameter(m, "limit", description="largest number of attacks on a queen")

    x = gp.Variable(m, "x", "binary", [i, j], description="queen on the cell")
    attacks = (
        gp.Sum(b.where[b.val != j.val], x[i, b])
        + gp.Sum(a.where[a.val != i.val], x[a, j])
        + gp.Sum(gp.Domain(a, b).where[up[i, j, a, b] | down[i, j, a, b]], x[a, b])
    )
    cells = 2 * (size - 1) + gp.Sum(gp.Domain(a, b).where[up[i, j, a, b] | down[i, j, a, b]], 1)
    row = gp.Equation(m, "row", domain=i)
    row[i] = gp.Sum(j, x[i, j]) <= 1
    column = gp.Equation(m, "column", domain=j)
    column[j] = gp.Sum(i, x[i, j]) <= 1
    rising = gp.Equation(m, "rising", domain=[i, j])
    rising[i, j] = gp.Sum(up[i, j, a, b], x[a, b]) + x[i, j] <= 1
    falling = gp.Equation(m, "falling", domain=[i, j])
    falling[i, j] = gp.Sum(down[i, j, a, b], x[a, b]) + x[i, j] <= 1
    limited = gp.Equation(m, "limited", domain=[i, j])
    limited[i, j] = attacks <= limit + (cells - limit) * (1 - x[i, j])
    dominated = gp.Equation(m, "dominated", domain=[i, j])
    dominated[i, j] = attacks + x[i, j] >= 1

    def optimize(name, sense, equations):
        model = gp.Model(m, name, equations=equations, problem="MIP", sense=sense, objective=gp.Sum((i, j), x[i, j]))
        model.solve(options=gp.Options(relative_optimality_gap=0, threads=4))
        assert model.status == gp.ModelStatus.OptimalGlobal
        return model.objective_value

    peaceful = optimize("peaceful", gp.Sense.MAX, [row, column, rising, falling])
    with_attacks = {}
    for attack in attack_limits:
        limit[...] = attack
        with_attacks[str(attack)] = optimize("attacks", gp.Sense.MAX, [limited])
    diagonals = optimize("diagonals", gp.Sense.MIN, [dominated, rising, falling])
    independent = optimize("independent", gp.Sense.MIN, [dominated, rising, falling, row, column])
    return {
        "peaceful": peaceful,
        "with_attacks": with_attacks,
        "dominating_diagonals": diagonals,
        "dominating_independent": independent,
    }


if __name__ == "__main__":
    print(solve())
