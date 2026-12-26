"""IBM Ponder This, January 2024: equation grid (callback_CP_IBM_Ponder_this_Challenge_Jan_2024.ipynb).

All ways to fill a 4 x 4 grid with the numbers 1 to 16 are found; the equations of the rows and
columns come from the challenge.
"""

import gamspy as gp
from _pool import all_solutions

SIGNS = {  # equation: (signs of the cells 1..16 that occur, right-hand side)
    "row1": ({1: 1, 2: 1, 3: -1, 4: -1}, 5),
    "row2": ({5: 1, 6: 1, 7: 1, 8: -1}, 10),
    "row3": ({9: 1, 10: -1, 11: 1, 12: 1}, 9),
    "row4": ({13: 1, 14: -1, 15: 1, 16: -1}, 0),
    "col1": ({1: 1, 5: 1, 9: 1, 13: -1}, 17),
    "col2": ({2: 1, 6: 1, 10: -1, 14: -1}, 8),
    "col3": ({3: 1, 7: -1, 11: -1, 15: 1}, 11),
    "col4": ({4: 1, 8: 1, 12: 1, 16: 1}, 48),
}


def solve():
    m = gp.Container()
    i = gp.Set(m, "i", records=range(1, 17), description="cells and numbers")
    v = gp.Alias(m, "v", i)
    e = gp.Set(m, "e", records=list(SIGNS), description="equations")
    sign = gp.Parameter(m, "sign", [e, i], records=[(k, a, s) for k, (row, _) in SIGNS.items() for a, s in row.items()])
    rhs = gp.Parameter(m, "rhs", domain=e, records=[(k, b) for k, (_, b) in SIGNS.items()])

    x = gp.Variable(m, "x", "binary", [i, v], description="cell i holds number v")
    one_number = gp.Equation(m, "one_number", domain=i)
    one_number[i] = gp.Sum(v, x[i, v]) == 1
    one_cell = gp.Equation(m, "one_cell", domain=v)
    one_cell[v] = gp.Sum(i, x[i, v]) == 1
    cage = gp.Equation(m, "cage", domain=e)
    cage[e] = gp.Sum((i, v), sign[e, i] * v.val * x[i, v]) == rhs[e]
    challenge = gp.Model(m, "challenge", equations=m.getEquations(), problem="MIP", sense=gp.Sense.FEASIBILITY)
    found = [
        [int(b) for (a, b), level in sorted(s["x"].items(), key=lambda k: int(k[0][0])) if level > 0.5]
        for s in all_solutions(challenge, x, threads=4)
    ]
    return {"solutions": len(found), "numbers": sorted(found)}


if __name__ == "__main__":
    print(solve())
