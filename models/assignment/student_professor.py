"""Assigning students to professors with three objectives (StudenttoProf.ipynb).

Professors rank the students and students the professors (higher is better). The total of the sums and the total of the
products of both ranks are maximized, and then the total of the professors for 30 lower limits on the total of the
students. The notebook starts the limits at the student total of one optimal solution for the professors, which is not
unique; here the best such total is used.
"""

import json
from pathlib import Path

import gamspy as gp

DATA = Path(__file__).resolve().parents[2] / "data" / "assignment" / "student_professor.json"
POINTS = 30


def solve():
    data = json.loads(DATA.read_text())
    m = gp.Container()
    j = gp.Set(m, "j", records=[f"s{k + 1}" for k in range(50)], description="students")
    i = gp.Set(m, "i", records=[f"p{k + 1}" for k in range(8)], description="professors")
    capacity = gp.Parameter(m, "capacity", domain=i, records=[(f"p{k + 1}", v) for k, v in enumerate(data["capacity"])])

    def matrix(name):
        return [(f"p{p + 1}", f"s{s + 1}", v) for p, row in enumerate(data[name]) for s, v in enumerate(row)]

    of_prof = gp.Parameter(m, "of_prof", domain=[i, j], records=matrix("P"), description="rank given by the professor")
    of_student = gp.Parameter(
        m, "of_student", domain=[i, j], records=matrix("Q"), description="rank given by the student"
    )
    weight = gp.Parameter(m, "weight", domain=[i, j])
    limit = gp.Parameter(m, "limit")
    u = gp.Variable(m, "u", type="binary", domain=[i, j])

    full = gp.Equation(m, "full", domain=i)
    full[i] = gp.Sum(j, u[i, j]) <= capacity[i]
    one = gp.Equation(m, "one", domain=j)
    one[j] = gp.Sum(i, u[i, j]) == 1
    students = gp.Equation(m, "students")
    students[...] = gp.Sum([i, j], of_student[i, j] * u[i, j]) >= limit
    model = gp.Model(
        m,
        "assignment",
        equations=m.getEquations(),
        problem="MIP",
        sense="max",
        objective=gp.Sum([i, j], weight[i, j] * u[i, j]),
    )

    def run(expression, lower=0):
        weight[i, j] = expression
        limit[...] = lower
        model.solve(options=gp.Options(relative_optimality_gap=0))
        assert model.status == gp.ModelStatus.OptimalGlobal
        return round(model.objective_value, 6)

    objective_sum = run(of_prof[i, j] + of_student[i, j])
    objective_product = run(of_prof[i, j] * of_student[i, j])
    best_prof = run(of_prof[i, j])
    best_student = run(of_student[i, j])
    # rank totals are integers up to 400, so the small weight only breaks ties between optimal solutions
    lowest_student = round((run(of_prof[i, j] + of_student[i, j] / 1000) - best_prof) * 1000)
    limits = [lowest_student + (best_student - lowest_student) * k / (POINTS - 1) for k in range(POINTS)]
    front = [run(of_prof[i, j], lower) for lower in limits]
    return {
        "objective_sum": objective_sum,
        "objective_product": objective_product,
        "best_prof": best_prof,
        "best_student": best_student,
        "limits": limits,
        "front": front,
    }


if __name__ == "__main__":
    print(solve())
