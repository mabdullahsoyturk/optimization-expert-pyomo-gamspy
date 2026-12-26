"""Linear support vector machine in primal and dual form, shared by two notebooks."""

import gamspy as gp


class SupportVectorMachine:
    """Points are {label: (features, class)} with class 1 or -1."""

    def __init__(self, points, cost, weight_bound=200, offset_bound=200):
        self.points = points
        self.m = m = gp.Container()
        count = len(next(iter(points.values()))[0])
        self.i = i = gp.Set(m, "i", records=list(points), description="samples")
        self.j = j = gp.Set(m, "j", records=[f"f{k + 1}" for k in range(count)], description="features")
        self.x = gp.Parameter(
            m,
            "x",
            domain=[i, j],
            records=[(p, f"f{k + 1}", v) for p, (row, _) in points.items() for k, v in enumerate(row)],
        )
        self.y = gp.Parameter(m, "y", domain=i, records=[(p, label) for p, (_, label) in points.items()])
        self.cost = cost
        self.w = gp.Variable(m, "w", domain=j, description="normal vector")
        self.w.lo[j], self.w.up[j] = -weight_bound, weight_bound
        self.beta = gp.Variable(m, "beta", description="offset")
        self.beta.lo[...], self.beta.up[...] = -offset_bound, offset_bound
        self.violation = gp.Variable(m, "violation", type="positive", domain=i)
        self.violation.up[i] = 200
        self.alpha = gp.Variable(m, "alpha", type="positive", domain=i, description="multiplier")
        self.alpha.up[i] = cost

    def _solve(self, name, equation, sense, objective):
        model = gp.Model(self.m, name, equations=[equation], problem="QCP", sense=sense, objective=objective)
        model.solve(options=gp.Options(relative_optimality_gap=0))
        assert model.status in (gp.ModelStatus.OptimalGlobal, gp.ModelStatus.OptimalLocal), model.status
        return model.objective_value

    def primal(self):
        i, j = self.i, self.j
        margin = gp.Equation(self.m, "margin", domain=i)
        margin[i] = self.y[i] * (gp.Sum(j, self.w[j] * self.x[i, j]) + self.beta) >= 1 - self.violation[i]
        return self._solve(
            "primal", margin, "min", 0.5 * gp.Sum(j, gp.math.sqr(self.w[j])) + self.cost * gp.Sum(i, self.violation[i])
        )

    def dual(self):
        """The quadratic form is written as the squared length of w = sum(y*alpha*x)."""
        i, j = self.i, self.j
        balance = gp.Equation(self.m, "balance")
        balance[...] = gp.Sum(i, self.y[i] * self.alpha[i]) == 0
        normal = gp.Sum(i, self.y[i] * self.alpha[i] * self.x[i, j])
        return self._solve("dual", balance, "max", gp.Sum(i, self.alpha[i]) - 0.5 * gp.Sum(j, gp.math.sqr(normal)))

    def error(self, points):
        """Share of wrong predictions of the primal solution; as in the notebooks, class 1 needs a value >= 1."""
        w, beta = list(self.w.toDict().values()), self.beta.toValue()
        wrong = [
            label != (1 if sum(a * b for a, b in zip(w, row)) + beta >= 1 else -1) for row, label in points.values()
        ]
        return sum(wrong) / len(wrong)
