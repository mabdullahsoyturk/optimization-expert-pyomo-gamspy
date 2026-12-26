"""LinkedIn Tango: suns (1) and moons (0) on a 6 x 6 board (TANGO_of_Linkedin_CP_Puzzle.ipynb).

Three of each kind per row and column, never three equal ones in a line, and some pairs that are equal or opposite.
"""

import gamspy as gp
from _pool import all_solutions

SUNS = [1, 15, 22, 29, 36, 6]
MOONS = [8, 31, 26, 16, 21, 11]
SAME = [(33, 34), (13, 19)]
DIFFERENT = [(18, 24), (3, 4)]


def solve():
    m = gp.Container()
    r = gp.Set(m, "r", records=range(1, 7), description="rows and columns")
    c = gp.Alias(m, "c", r)

    def cell(number):
        return str((number - 1) // 6 + 1), str((number - 1) % 6 + 1)

    sun = gp.Variable(m, "sun", "binary", [r, c])
    sun.fx[gp.Set(m, "suns", domain=[r, c], records=[cell(k) for k in SUNS])] = 1
    sun.fx[gp.Set(m, "moons", domain=[r, c], records=[cell(k) for k in MOONS])] = 0
    row = gp.Equation(m, "row", domain=r)
    row[r] = gp.Sum(c, sun[r, c]) == 3
    column = gp.Equation(m, "column", domain=c)
    column[c] = gp.Sum(r, sun[r, c]) == 3
    three_h = sun[r, c] + sun[r, c.lead(1)] + sun[r, c.lead(2)]
    three_v = sun[r, c] + sun[r.lead(1), c] + sun[r.lead(2), c]
    suns_h, moons_h, suns_v, moons_v = (
        gp.Equation(m, name, domain=[r, c]) for name in ("suns_h", "moons_h", "suns_v", "moons_v")
    )
    suns_h[r, c].where[c.val <= 4] = three_h <= 2
    moons_h[r, c].where[c.val <= 4] = three_h >= 1
    suns_v[r, c].where[r.val <= 4] = three_v <= 2
    moons_v[r, c].where[r.val <= 4] = three_v >= 1
    for n, (p, q) in enumerate(SAME):
        gp.Equation(m, f"same{n}")[...] = sun[cell(p)] == sun[cell(q)]
    for n, (p, q) in enumerate(DIFFERENT):
        gp.Equation(m, f"different{n}")[...] = sun[cell(p)] + sun[cell(q)] == 1

    tango = gp.Model(m, "tango", equations=m.getEquations(), problem="MIP", sense=gp.Sense.FEASIBILITY)
    solutions = [found["sun"] for found in all_solutions(tango, sun)]
    grid = [[round(solutions[0].get((str(a), str(b)), 0)) for b in range(1, 7)] for a in range(1, 7)]
    return {"solutions": len(solutions), "grid": grid}


if __name__ == "__main__":
    print(solve())
