"""Dual support vector machine with a polynomial kernel (Class_kernel_Dual_of_SVM_hard_constraint.ipynb).

The kernel is (1 + x*x')^2. The 49 points are the ones printed in the notebook, whose data file is not in the
repository.
"""

import json
from pathlib import Path

import gamspy as gp

DATA = Path(__file__).resolve().parents[2] / "data" / "machine_learning" / "svm_kernel_dual.json"
COST = 100


def solve():
    rows = {k: row for k, row in enumerate(json.loads(DATA.read_text())["rows"], 1)}
    kernel = {(a, b): (1 + p[0] * q[0] + p[1] * q[1]) ** 2 for a, p in rows.items() for b, q in rows.items()}
    m = gp.Container()
    i = gp.Set(m, "i", records=list(rows), description="samples")
    j = gp.Alias(m, "j", i)
    y = gp.Parameter(m, "y", domain=i, records=[(k, row[2]) for k, row in rows.items()], description="class 1 or -1")
    k = gp.Parameter(
        m, "k", domain=[i, i], records=[(*key, v) for key, v in kernel.items()], description="kernel matrix"
    )
    alpha = gp.Variable(m, "alpha", type="positive", domain=i)
    alpha.up[i] = COST

    balance = gp.Equation(m, "balance")
    balance[...] = gp.Sum(i, y[i] * alpha[i]) == 0
    model = gp.Model(
        m,
        "kernel_dual",
        equations=[balance],
        problem="QCP",
        sense="max",
        objective=gp.Sum(i, alpha[i]) - 0.5 * gp.Sum([i, j], y[i] * alpha[i] * k[i, j] * y[j] * alpha[j]),
    )
    model.solve(solver="CONOPT")
    assert model.status in (gp.ModelStatus.OptimalGlobal, gp.ModelStatus.OptimalLocal)  # the problem is convex
    level = {int(a): v for a, v in alpha.toDict().items()}
    free = [a for a, v in level.items() if 0.1 < v < COST - 0.1]
    offsets = [rows[a][2] - sum(v * kernel[b, a] * rows[b][2] for b, v in level.items()) for a in free]
    return {
        "objective": model.objective_value,
        "free_support_vectors": free,
        "offset": sum(offsets) / len(offsets),
        "alpha": level,
    }


if __name__ == "__main__":
    print(solve())
