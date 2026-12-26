"""Enumerate all solutions of a MIP with the CPLEX solution pool."""

import os

import gamspy as gp


def all_solutions(model, *variables, threads=1):
    """Return one {variable name: {labels: level}} per solution of `model` (a bounded pure integer program)."""
    container = model.container
    path = os.path.join(container.working_directory, "pool.gdx")
    model.solve(
        solver="cplex",
        options=gp.Options(relative_optimality_gap=0, threads=threads),
        solver_options={
            "solnpoolmerge": path,
            "solnpoolpop": 2,  # populate the pool instead of keeping the incumbents
            "solnpoolintensity": 4,  # enumerate everything
            "solnpoolcapacity": 100000,
            "populatelim": 100000,
        },
    )
    assert model.status == gp.ModelStatus.OptimalGlobal
    pool = gp.Container(load_from=path)
    # Levels of zero are not stored, so the names of the solutions come from the index of the merged file.
    solutions = {name: {v.name: {} for v in variables} for name in pool["index"].records.iloc[:, 0]}
    for variable in variables:
        for key, level in pool[variable.name].toDict().items():
            solution, *labels = key if isinstance(key, tuple) else (key,)
            solutions[solution][variable.name][tuple(labels)] = level
    return list(solutions.values())
