"""Reference values of the learning models: python oracle/a_machine_learning.py <upstream checkout> [model ...]"""

import itertools

import numpy as np
import pandas as pd
from a_harness import case, data, main, run


@case(
    "machine_learning/svm_primal_dual",
    "EXample_SVM_Primal_Dual_Classification_.ipynb, EXample_SVM_Primal_Dual_Classification_Corn_.ipynb",
    "The data are the ones printed in the notebook, which also prints the same results. The saved run of the second "
    "file stops because its data file is missing. rtol 1e-4: ipopt and the port agree on the weights only to about "
    "1e-5.",
    rtol=1e-4,
)
def svm_primal_dual():
    rows = data("machine_learning/svm_primal_dual.json")["rows"]
    df = pd.DataFrame(rows, columns=["x1", "x2", "output"]).astype({"output": int})
    name = "EXample_SVM_Primal_Dual_Classification_.ipynb"
    space = run(name, [2, 7, 11, 15, 16, 17], inject={7: {"df": df}})
    value, primal = space["value"], space["instance"]
    out = {
        "objective": value(primal.obj),
        "weights": [value(primal.w[j]) for j in ("x1", "x2")],
        "offset": value(primal.beta),
        "test_error": space["error"] / len(space["test_df"]),
    }
    space = run(name, [2, 7, 11, 15, 22], inject={7: {"df": df}})
    return out | {"objective_dual": value(space["instance"].obj)}


@case(
    "machine_learning/svm_kernel_necessity",
    "EX_final_SVM_Primal_Class_Kernel_Necessity_.ipynb",
    "200 points drawn with random seed 0. rtol 1e-4: accuracy of ipopt.",
    rtol=1e-4,
)
def svm_kernel_necessity():
    values = data("machine_learning/svm_kernel_necessity.json")
    name = "EX_final_SVM_Primal_Class_Kernel_Necessity_.ipynb"
    patches = [
        ("N = 2000", "N = 200"),
        ("df['x1'] = [-1 + 2 * random.random() for i in range(N)]", "df['x1'] = given['x1']"),
        ("df['x2'] = [-1 + 2 * random.random() for i in range(N)]", "df['x2'] = given['x2']"),
    ]
    space = run(name, [3, 4, 8, 12, 16, 17, 18], patches, inject={4: {"given": values}})
    assert list(space["test_df"].index) == values["test"]
    value = space["value"]
    out = {"objective": value(space["instance"].obj), "test_error": space["error"] / len(space["test_df"])}
    space = run(name, [3, 4, 8, 12, 16, 23], patches, inject={4: {"given": values}})
    return out | {"objective_dual": value(space["instance"].obj)}


@case(
    "machine_learning/svm_kernel_dual",
    "Class_kernel_Dual_of_SVM_hard_constraint.ipynb",
    "The points are the ones printed in the notebook; it prints the same offset. rtol 1e-4: the points have six "
    "decimals and ipopt stops at its default tolerance.",
    rtol=1e-4,
)
def svm_kernel_dual():
    df = pd.DataFrame(data("machine_learning/svm_kernel_dual.json")["rows"], columns=["x1", "x2", "y"])
    space = run("Class_kernel_Dual_of_SVM_hard_constraint.ipynb", [1, 4, 6, 8], inject={6: {"df": df}})
    return {
        "objective": space["value"](space["instance"].obj),
        "free_support_vectors": space["svm_points"],
        "offset": float(space["b"]),
    }


def separable_subsets(x):
    """All subsets of the points that a line separates from the rest, as rows of a 0-1 matrix."""
    n = len(x)
    angles = sorted({float(np.arctan2(*(x[a] - x[b])[::-1]) + np.pi / 2) % np.pi for a in range(n) for b in range(a)})
    middle = [(a + b) / 2 for a, b in zip(angles, angles[1:] + [angles[0] + np.pi])]
    subsets = set()
    for angle in middle:
        order = np.argsort(x @ [np.cos(angle), np.sin(angle)])
        for size in range(1, n):
            for chosen in (order[:size], order[size:]):
                subsets.add(tuple(np.isin(np.arange(n), chosen).astype(int).tolist()))
    return np.array(sorted(subsets))


def squared_error(x, members):
    """Sum of squared distances to the mean for clusters given as rows of a 0-1 matrix; infinite for empty ones."""
    count, square = members.sum(axis=-1), members @ (x**2).sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(count > 0, square - ((members @ x) ** 2).sum(axis=-1) / count, np.inf)


@case(
    "machine_learning/clustering",
    "Clustering_Kmean_class.ipynb",
    "The points are the ones printed in the notebook, which prints no objective values and uses CPLEX on the NEOS "
    "server. gurobipy did not finish the K-means model within ten minutes, so both values come from enumeration. "
    "K-means: the clusters of an optimal solution are separated by lines, and all such clusterings are tried. "
    "K-medoids: all sets of three centres are tried. rtol 1e-5: feasibility tolerance of the MIQCP.",
    kind="derived",
    rtol=1e-5,
)
def clustering():
    x = np.array(data("machine_learning/clustering.json")["points"])
    d2 = ((x[:, None] - x[None]) ** 2).sum(axis=2)
    medoids = min(d2[list(t)].min(axis=0).sum() for t in itertools.combinations(range(len(x)), 3))

    half = separable_subsets(x)
    first = np.unique(np.concatenate([half[k] * half[k:] for k in range(len(half))]), axis=0)
    first = first[first.any(axis=1)]
    best, clusters = np.inf, None
    for one in first:
        second = (1 - one) * half
        total = squared_error(x, one) + squared_error(x, second) + squared_error(x, 1 - one - second)
        k = int(np.argmin(total))
        if total[k] < best:
            best, clusters = float(total[k]), (one, second[k], 1 - one - second[k])
    # the notebook excludes clusters with points further apart than this; the best clustering respects it
    assert all(d2[np.ix_(c == 1, c == 1)].max() <= d2.max() / 2 for c in clusters)
    return {"objective_means": best, "objective_medoids": float(medoids)}


@case(
    "machine_learning/kmeans",
    "Kmeans_Class.ipynb",
    "The notebook prints 6130 for the second model. Solved with gurobipy and HiGHS instead of CPLEX on the NEOS "
    "server.",
)
def kmeans():
    df = pd.DataFrame(data("machine_learning/kmeans.json")["points"], columns=["x1", "x2"])
    imports = ("solver_manager = pe.SolverManagerFactory('neos')", "solver_manager = SolverManagerFactory('neos')")
    space = run("Kmeans_Class.ipynb", [1, 10], [imports], inject={10: {"df": df}})
    out = {"objective_means": space["value"](space["instance"].obj)}
    space = run("Kmeans_Class.ipynb", [1, 12], [imports], inject={12: {"df": df}})
    return out | {"objective_exemplars": space["value"](space["instance"].obj)}


@case(
    "machine_learning/multi_curve_regression",
    "regression-multiline-V4.ipynb",
    "The first 14 of 20 points drawn with random seed 0. Solved with HiGHS and gap 0.",
)
def multi_curve_regression():
    values = data("machine_learning/multi_curve_regression.json")
    count = 14
    df = pd.DataFrame({"x": values["x"][:count], "y": values["y"][:count]})
    space = run("regression-multiline-V4.ipynb", [0, 3], inject={3: {"df": df, "N": count}})
    return {"objective": space["value"](space["instance"].obj)}


@case(
    "machine_learning/projectile",
    "projectile- GitHub-V2.ipynb",
    "The random instance with ten targets of the notebook, drawn with seed 0; the notebook gets the same time, the "
    "lower bound, for its 3377 targets. Local solution of ipopt.",
)
def projectile():
    values = data("machine_learning/projectile.json")
    df = pd.DataFrame({"x": values["x"], "y": values["y"]})
    times = ("df['ti'] = [5 * random.random() for i in range(N)]", "df['ti'] = launch")
    names = {"df": df, "N": len(df), "launch": values["launch"]}
    image = ("from skimage.transform import rescale, resize, downscale_local_mean", "")
    space = run("projectile- GitHub-V2.ipynb", [0, 5, 6, 7, 8], [image, times], inject={5: names})
    return {"objective": round(space["value"](space["instance"].obj1), 6)}


if __name__ == "__main__":
    main()
