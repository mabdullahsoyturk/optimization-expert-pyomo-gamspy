"""Reference values of the assignment models: python oracle/a_assignment.py <upstream checkout> [model ...]"""

from a_harness import case, data, main, optimal, run


@case(
    "assignment/stable_marriage",
    "stable_marriage_CP.ipynb",
    "The notebook prints the same value for the ranks it prints.",
)
def stable_marriage():
    men, women = (
        [[4, 3, 2, 1, 5], [4, 1, 3, 2, 5], [5, 3, 2, 4, 1], [1, 5, 4, 3, 2], [5, 1, 2, 4, 3]],
        [
            [4, 1, 3, 2, 5],
            [5, 3, 2, 4, 1],
            [5, 1, 2, 4, 3],
            [1, 5, 4, 3, 2],
            [4, 3, 2, 1, 5],
        ],
    )
    names_m = ["Adam", "Bob", "Charlie", "Dave", "Edgar"]
    names_w = ["Alice", "Barbara", "Claire", "Doris", "Elsie"]
    rank = {(m, w): men[a][b] for a, m in enumerate(names_m) for b, w in enumerate(names_w)}
    rank |= {(w, m): women[b][a] for a, m in enumerate(names_m) for b, w in enumerate(names_w)}
    printer = ("solution_printer = VarArraySolutionPrinter(U, men, women)", "solution_printer = None")
    run("stable_marriage_CP.ipynb", [2, 11], [printer], inject={11: {"men": names_m, "women": names_w, "data": rank}})
    return {"objective": optimal()}


@case(
    "assignment/student_professor",
    "StudenttoProf.ipynb",
    "Ranks and capacities drawn with random seed 0. The notebook starts its limits at the student total of whichever "
    "solution the solver returns for the professors; this start is replaced by the largest such total, found with a "
    "small weight on the students.",
)
def student_professor():
    values = data("assignment/student_professor.json")
    p = {(i + 1, j + 1): v for i, row in enumerate(values["P"]) for j, v in enumerate(row)}
    q = {(i + 1, j + 1): v for i, row in enumerate(values["Q"]) for j, v in enumerate(row)}
    names = {"P": p, "Q": q, "cap": dict(enumerate(values["capacity"], 1)), "Nprof": 8, "Nstudent": 50}
    tie = ("OF1min = value(instance.obj_students)", "\n".join([
        "for (i, j) in P:",
        "    instance.Coef[i, j] = P[i, j] + Q[i, j] / 1000",
        "opt.solve(instance)",
        "OF1min = round(value(instance.obj_students))",
        "assert round(value(instance.obj_prof)) == round(value(sum(P[i, j] * instance.U[i, j] for (i, j) in P)))",
    ]))  # fmt: skip
    out = {}
    space = run("StudenttoProf.ipynb", [1, 7], inject={7: names})
    out["objective_sum"] = round(space["value"](space["instance"].obj))
    space = run("StudenttoProf.ipynb", [1, 7, 10], inject={7: names})
    out["objective_product"] = round(space["value"](space["instance"].obj))
    space = run("StudenttoProf.ipynb", [1, 13, 14, 15, 16], [tie], inject={13: names})
    out["best_prof"], out["best_student"] = round(space["OF2max"]), round(space["OF1max"])
    out["front"] = [round(v) for v in space["OF2"]]
    return out


@case("assignment/pairing", "Pairing CP.ipynb", "The notebook prints the same value.")
def pairing():
    task_data = {
        "costs": data("assignment/pairing.json")["costs"],
        "duration": {0: 9, 1: 12, 2: 3, 3: 15, 4: 6, 5: 6, 6: 15, 7: 15, 8: 9, 9: 21},
        "unique_pairs": [[7, 1], [9, 3], [2, 4]],
        "team_members": list(range(20)),
        "tasks": list(range(10)),
        "__name__": "__main__",
    }
    run("Pairing CP.ipynb", [1, 6], inject={6: task_data})
    return {"objective": optimal()}


@case("assignment/christmas_gifts", "Gift-Christmas.ipynb", "The notebook prints the same value.")
def christmas_gifts():
    space = run("Gift-Christmas.ipynb", [0, 1, 3, 4])
    return {"objective": round(space["value"](space["instance"].OF), 6)}


@case(
    "assignment/secret_santa",
    "Secret_Santa_Circuit_Advanced_CP.ipynb",
    "The notebook prints no objective value. The groups are the ones it prints.",
)
def secret_santa():
    groups = {0: [2, 11], 1: [7], 2: [0, 5, 9, 13], 3: [4, 12, 14, 15], 4: [1, 3, 6, 8, 10], 5: []}
    person = {n: g for g, members in groups.items() for n in members}
    distance = {(i, j): d for i, j, d in data("assignment/secret_santa.json")["distance"]}
    names = {"groups": groups, "person_g": person, "connect": distance}
    run("Secret_Santa_Circuit_Advanced_CP.ipynb", [2, 4, 5, 8, 10], inject={8: names})
    return {"objective": optimal(0), "objective_groups": optimal(1)}


@case(
    "assignment/social_golfer",
    "Social golfer.ipynb",
    "Feasibility problem with many solutions. The notebook prints a plan for seven days in which all 105 pairs meet "
    "once.",
    kind="published",
)
def social_golfer():
    return {"feasible": True, "days": 7}


if __name__ == "__main__":
    main()
