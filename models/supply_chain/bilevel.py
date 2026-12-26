"""Bilevel problem solved with the KKT conditions of the lower level (bilevel-github-single-bilevel-multi-EX2.ipynb).

    min x - 4y  subject to  x >= 0  and  y solves  min y  s.t.  -x - y + 3 <= 0, -2x + y <= 0, 2x + y - 12 <= 0,
                                                              -3x + 2y + 4 <= 0, -y <= 0

The notebook writes the lower level as max -y but adds the constraints to the Lagrangian with the sign that belongs to a
minimization. Its stationarity condition therefore describes the largest y. `objective` is the result of the notebook,
and `objective_correct_sign` is the solution of the stated problem. The complementarity products become SOS1 sets, which
makes the model a MIP. The README of the repository also mentions several followers, but the notebook has only this
problem.
"""

import gamspy as gp

CONSTRAINTS = {  # a*x + b*y + c <= 0
    "g1": (-1, -1, 3),
    "g2": (-2, 1, 0),
    "g3": (2, 1, -12),
    "g4": (-3, 2, 4),
    "g5": (0, -1, 0),
}


def solve():
    m = gp.Container()
    k = gp.Set(m, "k", records=list(CONSTRAINTS), description="constraints of the lower level")
    side = gp.Set(m, "side", records=["slack", "multiplier"])
    a = gp.Parameter(m, "a", domain=k, records=[(q, v[0]) for q, v in CONSTRAINTS.items()])
    b = gp.Parameter(m, "b", domain=k, records=[(q, v[1]) for q, v in CONSTRAINTS.items()])
    c = gp.Parameter(m, "c", domain=k, records=[(q, v[2]) for q, v in CONSTRAINTS.items()])
    gradient = gp.Parameter(m, "gradient", description="derivative of the lower objective in the Lagrangian")
    x = gp.Variable(m, "x", type="positive")
    y = gp.Variable(m, "y", type="positive")
    pair = gp.Variable(m, "pair", type="sos1", domain=[k, side], description="only one of the two is nonzero")

    lower = gp.Equation(m, "lower", domain=k)
    lower[k] = a[k] * x + b[k] * y + c[k] + pair[k, "slack"] == 0
    stationarity = gp.Equation(m, "stationarity")
    stationarity[...] = gradient + gp.Sum(k, b[k] * pair[k, "multiplier"]) == 0
    model = gp.Model(m, "bilevel", equations=m.getEquations(), problem="MIP", sense="min", objective=x - 4 * y)

    def run(sign):
        gradient[...] = sign
        model.solve(options=gp.Options(relative_optimality_gap=0))
        assert model.status == gp.ModelStatus.OptimalGlobal
        return round(model.objective_value, 6), [x.toValue(), y.toValue()]

    objective, point = run(-1)
    correct, correct_point = run(1)
    return {
        "objective": objective,
        "point": point,
        "objective_correct_sign": correct,
        "point_correct_sign": correct_point,
    }


if __name__ == "__main__":
    print(solve())
