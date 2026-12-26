"""Reference values of the scheduling models: python oracle/a_scheduling.py <upstream checkout> [model ...]"""

import pandas as pd
from a_harness import UPSTREAM, case, main, optimal, run


@case(
    "scheduling/job_shop_idle_time",
    "JobShop_CP_ORTools_Idle_time.ipynb",
    "The notebook prints 66 (optimal) and 19775 (not proven).",
)
def job_shop_idle_time():
    run("JobShop_CP_ORTools_Idle_time.ipynb", [2, 3, 4, 9, 11, 12], [("plot_results()", "pass")])
    return {"makespan": optimal(0), "objective_idle": optimal(1)}


@case("scheduling/maintenance_job_shop", "maintenance_CP.py, data_maintenance_CP.py")
def maintenance_job_shop():
    run("maintenance_CP.py")
    return {"objective": optimal()}


@case(
    "scheduling/rcpsp",
    "RCPSP_Cummulative_CP.ipynb",
    "The first 20 tasks and the end of the project; tasks without a remaining successor are followed by the end. For "
    "all 32 tasks CP-SAT proves the optimum 62, which CPLEX does not prove for the MIP within ten minutes.",
)
def rcpsp():
    tasks = run("RCPSP_Cummulative_CP.ipynb", [2, 3])["df"]
    keep = [*range(20), len(tasks) - 1]
    rows = []
    for k in keep[:-1]:
        left = [s for s in tasks["suc"][k] if s <= 20]
        rows.append([tasks["duration"][k], tasks["load"][k], left or [21]])
    rows.append([0, [0, 0, 0, 0], []])
    first = pd.DataFrame(rows, columns=["duration", "load", "suc"])
    run("RCPSP_Cummulative_CP.ipynb", [2, 3, 4, 5], inject={5: {"df": first}})
    return {"objective": optimal()}


@case("scheduling/multi_mode_rcpsp", "mrcpsp.ipynb")
def multi_mode_rcpsp():
    space = run("mrcpsp.ipynb", [2, 3, 4])
    return {"objective": round(space["value"](space["model"].Obj), 6)}


@case("scheduling/project_schedule", "Project-Class-module-github.ipynb", "The notebook prints the same value, 838.")
def project_schedule():
    space = run("Project-Class-module-github.ipynb", [0, 1, 2, 3, 4])
    return {"objective": round(space["value"](space["instance"].obj1), 6)}


@case(
    "scheduling/project_schedule_moo",
    "Project-Class-module-github-MOO.ipynb",
    "The largest limit depends on which optimal solution the first solve returns; it is fixed at 1543, the value "
    "printed in the notebook. The printed maximum loads are the same.",
)
def project_schedule_moo():
    space = run("Project-Class-module-github-MOO.ipynb", [0, 1, 2, 3, 4, 5, 6, 7], inject={6: {"maxOF2": 1543}})
    return {
        "min_maxload": round(space["minOF1"], 6),
        "min_weighted_time": round(space["minOF2"], 6),
        "front": [round(v, 6) for v in space["OF1_vec"]],
    }


@case(
    "scheduling/shift_scheduling",
    "shift_scheduling_CP.ipynb",
    "The notebook prints 38 as the best solution after 10 seconds with a bound of 17. The same model run here for 900"
    " seconds ends with the same solution and bound. CPLEX proves in the port that 38 is optimal.",
    kind="published",
)
def shift_scheduling():
    return {"objective": 38}


@case(
    "scheduling/nurse_automaton",
    "automation.py",
    "Feasibility problem; many rosters are feasible, so only the status is compared.",
)
def nurse_automaton():
    run("automation.py")
    optimal()
    return {"feasible": True}


@case("scheduling/hospital_staff", "Hospital_CP.ipynb", "The notebook prints the same value, 12.")
def hospital_staff():
    run("Hospital_CP.ipynb", [2, 4, 6])
    return {"objective": optimal()}


@case(
    "scheduling/airline_two_stage",
    "Airliner-twostage.ipynb",
    "The notebook never passes the probabilities, seat sizes and prices of its data file to the model, so they are "
    "all 1; `objective` is that model. `objective_with_data` is the notebook with the three parameters initialised "
    "from the file.",
)
def airline_two_stage():
    table = pd.read_csv(UPSTREAM / "Airliner-v2.csv")
    read = "df = pd.read_csv(\"Airliner-v2.csv\", delimiter=',', skiprows=0, low_memory=False)"
    space = run("Airliner-twostage.ipynb", [0, 1, 2, 3], [(read, "pass")], inject={1: {"df": table}})
    out = {"objective": round(space["value"](space["instance"].obj), 6)}
    patches = [
        (read, "pass"),
        (
            "model.pr = Param(model.s, mutable=True, initialize=1)",
            "model.pr = Param(model.s, initialize=lambda m, s: float(df.Prob[s - 1]))",
        ),
        (
            "model.V = Param(model.clas, mutable=True, initialize=1)",
            "model.V = Param(model.clas, initialize=lambda m, c: float(df.Value[c - 1]))",
        ),
        (
            "model.coef = Param(model.clas, mutable=True, initialize=1)",
            "model.coef = Param(model.clas, initialize=lambda m, c: float(df.Space[c - 1]))",
        ),
    ]
    space = run("Airliner-twostage.ipynb", [0, 1, 2, 3], patches, inject={1: {"df": table}})
    return out | {"objective_with_data": round(space["value"](space["instance"].obj), 6)}


@case("scheduling/movie_shooting", "Movie_shooting.ipynb", "The notebook prints the same values.")
def movie_shooting():
    cells = {
        "base": 7,
        "symmetry_breaking": 10,
        "actors_apart": 12,
        "scene_order": 14,
        "consecutive_scenes": 16,
        "max_scenes": 18,
        "max_actors": 21,
        "max_days": 23,
        "absences": 26,
    }
    run("Movie_shooting.ipynb", [2, 3, 4, *cells.values()], [("plot_results()", "pass")])
    return {name: optimal(k) for k, name in enumerate(cells)}


@case("scheduling/team_meeting", "TeamMeeting.ipynb")
def team_meeting():
    run("TeamMeeting.ipynb", [1, 2])
    return {"objective": optimal()}


if __name__ == "__main__":
    main()
