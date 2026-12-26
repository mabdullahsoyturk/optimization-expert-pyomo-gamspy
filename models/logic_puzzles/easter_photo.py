"""Line up nine eggs so that many wishes to stand next to a friend are met (Easter Photo.ipynb).

The big-M model of the notebook has a weak bound. The equation `beside` is redundant for integer points and was added
to prove optimality quickly.
"""

import gamspy as gp

WISHES = {1: [3, 5, 8], 2: [5, 9], 3: [4, 5], 4: [1, 5], 5: [1, 6], 6: [1, 9], 7: [3, 8], 8: [9, 7]}


def solve():
    size = 9
    m = gp.Container()
    n = gp.Set(m, "n", records=range(1, size + 1), description="eggs and positions")
    k, i = gp.Alias(m, "k", n), gp.Alias(m, "i", n)
    wish = gp.Set(m, "wish", domain=[n, k], records=[(a, b) for a, friends in WISHES.items() for b in friends])

    at = gp.Variable(m, "at", "binary", [n, i], description="egg n stands at position i")
    pos = gp.Variable(m, "pos", "free", n, description="position of egg n")
    met = gp.Variable(m, "met", "binary", [n, k], description="the wish of n to stand next to k is met")
    pos.lo[n] = 1
    pos.up[n] = size

    one_position = gp.Equation(m, "one_position", domain=n)
    one_position[n] = gp.Sum(i, at[n, i]) == 1
    one_egg = gp.Equation(m, "one_egg", domain=i)
    one_egg[i] = gp.Sum(n, at[n, i]) == 1
    position = gp.Equation(m, "position", domain=n)
    position[n] = gp.Sum(i, i.val * at[n, i]) == pos[n]
    right = gp.Equation(m, "right", domain=[n, k])
    right[wish[n, k]] = pos[n] - pos[k] <= 1 + size * (1 - met[n, k])
    left = gp.Equation(m, "left", domain=[n, k])
    left[wish[n, k]] = -(pos[n] - pos[k]) <= 1 + size * (1 - met[n, k])
    beside = gp.Equation(m, "beside", domain=[n, k, i])
    beside[wish[n, k], i] = met[n, k] + at[n, i] <= 1 + at[k, i.lag(1)] + at[k, i.lead(1)]

    photo = gp.Model(
        m, "photo", equations=m.getEquations(), problem="MIP", sense=gp.Sense.MAX, objective=gp.Sum(wish, met[wish])
    )
    photo.solve(options=gp.Options(relative_optimality_gap=0, threads=2, time_limit=150))
    assert photo.status == gp.ModelStatus.OptimalGlobal
    return {"objective": photo.objective_value, "order": sorted(pos.toDict(), key=pos.toDict().get)}


if __name__ == "__main__":
    print(solve())
