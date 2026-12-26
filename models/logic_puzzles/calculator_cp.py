"""Fewest key presses on a calculator with the buttons +1 and x10 (calculator_cp.py).

Solved for every prime between 900 and 1000, as upstream; the conditional constraints use big-M terms, which
are tight because the number on display is at least 1 and never falls.
"""

import gamspy as gp


def primes_between(a, b):
    return [n for n in range(a, b + 1) if n > 1 and all(n % d for d in range(2, int(n**0.5) + 1))]


def solve():
    m = gp.Container()
    s = gp.Set(m, "s", records=range(1, 51), description="steps")
    target = gp.Parameter(m, "target")
    press = gp.Variable(m, "press", "binary", s, description="a key is pressed in step s")
    plus = gp.Variable(m, "plus", "binary", s)
    times = gp.Variable(m, "times", "binary", s)
    disp = gp.Variable(m, "disp", "integer", s, description="number on display after step s")
    later = ~s.first
    before = disp[s.lag(1)]

    one_key = gp.Equation(m, "one_key", domain=s)
    one_key[s] = plus[s] + times[s] == press[s]
    plus_up = gp.Equation(m, "plus_up", domain=s, description="also keeps the number when no key is pressed")
    plus_up[s].where[later] = disp[s] <= before + plus[s] + 0.9 * target * times[s]
    grow = gp.Equation(m, "grow", domain=s)
    grow[s].where[later] = disp[s] >= before + press[s]
    times_up = gp.Equation(m, "times_up", domain=s)
    times_up[s].where[later] = disp[s] <= 10 * before
    times_down = gp.Equation(m, "times_down", domain=s)
    times_down[s].where[later] = disp[s] >= 10 * before - 9 * target * (1 - times[s])
    stop = gp.Equation(m, "stop", domain=s)
    stop[s].where[later & ~s.last] = disp[s] >= target * (1 - press[s.lead(1)])

    calculator = gp.Model(
        m,
        "calculator",
        equations=m.getEquations(),
        problem="MIP",
        sense=gp.Sense.MIN,
        objective=gp.Sum(s, s.val * press[s]),
    )
    keys = {}
    for number in primes_between(900, 1000):
        target[...] = number
        disp.lo[s] = gp.math.Min(s.val, target)
        disp.up[s] = target
        disp.fx["1"] = 1
        disp.fx["50"] = target
        calculator.solve(options=gp.Options(relative_optimality_gap=0, threads=4))
        assert calculator.status == gp.ModelStatus.OptimalGlobal
        keys[str(number)] = round(sum(press.toDict().values()))
    return {"keys": keys}


if __name__ == "__main__":
    print(solve())
