"""Hospital roster with balanced preference scores (Hospital_CP.ipynb).

Fifteen workers cover three shifts on 30 days with two workers each, and the difference between the largest and the
smallest sum of preferences is minimized. The preferences are the ones of the notebook (random seed 42).
"""

import gamspy as gp

DAYS, WORKERS = 30, 15
PREFERENCE = {"M": "311321113133313", "A": "211111331313333", "N": "212321132221121"}  # one digit per worker
APART = ("w9", "w8")  # never in the same shift


def solve():
    m = gp.Container()
    d = gp.Set(m, "d", records=[f"d{k}" for k in range(DAYS)], description="days, the first one is a Sunday")
    weekend = gp.Set(m, "weekend", domain=d, records=[f"d{k}" for k in range(DAYS) if k % 7 in (0, 6)])
    w = gp.Set(m, "w", records=[f"w{k + 1}" for k in range(WORKERS)], description="workers")
    w2 = gp.Alias(m, "w2", w)
    s = gp.Set(m, "s", records=list(PREFERENCE), description="morning, afternoon, night")
    preference = gp.Parameter(
        m,
        "preference",
        domain=[w, s],
        records=[(f"w{k + 1}", a, int(v)) for a, row in PREFERENCE.items() for k, v in enumerate(row)],
    )
    x = gp.Variable(m, "x", type="binary", domain=[w, s, d])
    low = gp.Variable(m, "low", type="integer", description="smallest score")
    high = gp.Variable(m, "high", type="integer", description="largest score")
    low.up[...], high.up[...] = 200, 200

    cover = gp.Equation(m, "cover", domain=[s, d])
    cover[s, d] = gp.Sum(w, x[w, s, d]) == 2
    one_shift = gp.Equation(m, "one_shift", domain=[w, d])
    one_shift[w, d] = gp.Sum(s, x[w, s, d]) <= 1
    max_nights = gp.Equation(m, "max_nights", domain=w)
    max_nights[w] = gp.Sum(d, x[w, "N", d]) <= 4
    rest = gp.Equation(m, "rest", domain=[w, d], description="no morning shift after a night shift")
    rest[w, d].where[gp.Ord(d) < gp.Card(d)] = x[w, "N", d] + x[w, "M", d.lead(1)] <= 1
    no_two_nights = gp.Equation(m, "no_two_nights", domain=[w, d])
    no_two_nights[w, d].where[gp.Ord(d) < gp.Card(d)] = x[w, "N", d] + x[w, "N", d.lead(1)] <= 1
    weekend_low = gp.Equation(m, "weekend_low", domain=w)
    weekend_low[w] = gp.Sum([weekend[d], s], x[w, s, d]) >= 2
    weekend_high = gp.Equation(m, "weekend_high", domain=w)
    weekend_high[w] = gp.Sum([weekend[d], s], x[w, s, d]) <= 4
    score_low = gp.Equation(m, "score_low", domain=w)
    score_low[w] = low <= gp.Sum([s, d], preference[w, s] * x[w, s, d])
    score_high = gp.Equation(m, "score_high", domain=w)
    score_high[w] = high >= gp.Sum([s, d], preference[w, s] * x[w, s, d])
    apart = gp.Equation(m, "apart", domain=[s, d])
    apart[s, d] = x[APART[0], s, d] + x[APART[1], s, d] <= 1
    balance = gp.Equation(m, "balance", domain=[w, w], description="similar numbers of shifts")
    balance[w, w2].where[~w.sameAs(w2)] = gp.Sum([s, d], x[w, s, d]) - gp.Sum([s, d], x[w2, s, d]) <= 2

    model = gp.Model(m, "hospital", equations=m.getEquations(), problem="MIP", sense="min", objective=high - low)
    model.solve(options=gp.Options(relative_optimality_gap=0, threads=4, time_limit=600))
    assert model.status == gp.ModelStatus.OptimalGlobal, model.status
    shifts = {(a, c): b for (a, b, c), v in x.toDict().items() if v > 0.5}
    return {"objective": round(model.objective_value), "shifts": shifts}


if __name__ == "__main__":
    print(solve())
