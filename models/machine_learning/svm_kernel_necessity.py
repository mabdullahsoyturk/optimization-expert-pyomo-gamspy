"""Support vector machine with derived features for circular data (EX_final_SVM_Primal_Class_Kernel_Necessity_.ipynb).

Points inside and outside a circle are separated with the features x1, x2, x1*x2, d1, d2, x1 + x2 and x1^2 + x2^2. The
notebook prints the primal for 2000 and the dual for 200 random points; here both use 200 points.
"""

import json
from pathlib import Path

from _svm import SupportVectorMachine

DATA = Path(__file__).resolve().parents[2] / "data" / "machine_learning" / "svm_kernel_necessity.json"


def features(a, b):
    half = 0.5 * abs(a - b)
    return a, b, a * b, a + half, b + half, a + b, a * a + b * b


def solve():
    data = json.loads(DATA.read_text())
    points = {
        k: (features(a, b), -1 if a * a + b * b > 1 else 1) for k, (a, b) in enumerate(zip(data["x1"], data["x2"]))
    }
    test = {k: points.pop(k) for k in data["test"]}
    svm = SupportVectorMachine(points, cost=0.5, offset_bound=300)
    return {
        "objective": svm.primal(),
        "weights": list(svm.w.toDict().values()),
        "test_error": svm.error(test),
        "objective_dual": svm.dual(),
    }


if __name__ == "__main__":
    print(solve())
