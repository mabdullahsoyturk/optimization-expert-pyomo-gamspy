"""Assigning team meetings to time slots with few double bookings (TeamMeeting.ipynb)."""

import gamspy as gp

MEMBERS = {
    "team1": [1, 6, 10, 11, 13, 15, 17, 19],
    "team2": [8, 10, 11, 14, 15],
    "team3": [2, 3, 5, 6, 14, 17, 20],
    "team4": [8, 14, 18, 19],
    "team5": [3, 4, 10, 11, 12, 17, 20],
    "team6": [1, 4, 7, 11, 12, 13, 17],
}


def solve():
    m = gp.Container()
    p = gp.Set(m, "p", records=[f"p{k + 1}" for k in range(20)], description="persons")
    g = gp.Set(m, "g", records=list(MEMBERS), description="teams")
    t = gp.Set(m, "t", records=["slot1", "slot2", "slot3"], description="time slots")
    member = gp.Set(m, "member", domain=[g, p], records=[(k, f"p{q}") for k, v in MEMBERS.items() for q in v])
    x = gp.Variable(m, "x", type="binary", domain=[g, t], description="team meets in the slot")
    over = gp.Variable(
        m, "over", type="positive", domain=[p, t], description="meetings in the same slot beyond the first"
    )

    once = gp.Equation(m, "once", domain=g)
    once[g] = gp.Sum(t, x[g, t]) == 1
    overlap = gp.Equation(m, "overlap", domain=[p, t])
    overlap[p, t] = gp.Sum(member[g, p], x[g, t]) - 1 <= over[p, t]
    model = gp.Model(
        m, "meetings", equations=m.getEquations(), problem="MIP", sense="min", objective=gp.Sum([p, t], over[p, t])
    )
    model.solve(options=gp.Options(relative_optimality_gap=0))
    assert model.status == gp.ModelStatus.OptimalGlobal
    slots = {a: b for (a, b), v in x.toDict().items() if v > 0.5}
    return {"objective": round(model.objective_value, 6), "slots": slots}


if __name__ == "__main__":
    print(solve())
