"""Support vector machine in primal and dual form (EXample_SVM_Primal_Dual_Classification_.ipynb).

The data are the 20 random points printed in the notebook, four of them are used as the test set. The model of
EXample_SVM_Primal_Dual_Classification_Corn_.ipynb is the same; its data file is not included.
"""

import json
from pathlib import Path

from _svm import SupportVectorMachine

DATA = Path(__file__).resolve().parents[2] / "data" / "machine_learning" / "svm_primal_dual.json"
TEST = [0, 17, 15, 1]


def solve():
    points = {k: ((a, b), int(2 * c - 1)) for k, (a, b, c) in enumerate(json.loads(DATA.read_text())["rows"])}
    svm = SupportVectorMachine({k: v for k, v in points.items() if k not in TEST}, cost=0.5)
    return {
        "objective": svm.primal(),
        "weights": list(svm.w.toDict().values()),
        "offset": svm.beta.toValue(),
        "test_error": svm.error({k: points[k] for k in TEST}),
        "objective_dual": svm.dual(),
        "support_vectors": [int(k) for k, v in svm.alpha.toDict().items() if v > 0.01],
    }


if __name__ == "__main__":
    print(solve())
