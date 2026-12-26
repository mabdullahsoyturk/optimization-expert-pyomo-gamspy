"""Zebra puzzle with integer house numbers and all-different constraints (zebra_CP_v2.py).

All-different is written with assignment binaries, and "next to" (a distance of exactly one) with one
binary that selects the side.
"""

import gamspy as gp

CATEGORIES = {
    "colors": ["Yellow", "Blue", "Red", "Ivory", "Green"],
    "nationalities": ["Norwegian", "Ukrainian", "Englishman", "Spaniard", "Japanese"],
    "drinks": ["Water", "Tea", "Milk", "Orange Juice", "Coffee"],
    "cigarettes": ["Kools", "Chesterfields", "Old Gold", "Lucky Strike", "Parliaments"],
    "pets": ["Fox", "Horse", "Snails", "Dog", "Zebra"],
}
OFFSET = {  # pos[a] == pos[b] + offset
    ("Englishman", "Red"): 0,
    ("Spaniard", "Dog"): 0,
    ("Coffee", "Green"): 0,
    ("Tea", "Ukrainian"): 0,
    ("Old Gold", "Snails"): 0,
    ("Kools", "Yellow"): 0,
    ("Orange Juice", "Lucky Strike"): 0,
    ("Japanese", "Parliaments"): 0,
    ("Green", "Ivory"): 1,
}
NEXT_TO = [("Chesterfields", "Fox"), ("Kools", "Horse"), ("Norwegian", "Blue")]


def solve():
    m = gp.Container()
    c = gp.Set(m, "c", records=list(CATEGORIES), description="categories")
    e = gp.Set(m, "e", records=[v for values in CATEGORIES.values() for v in values], description="attributes")
    e2 = gp.Alias(m, "e2", e)
    p = gp.Set(m, "p", records=range(1, 6), description="house numbers")
    belongs = gp.Set(m, "belongs", domain=[c, e], records=[(k, v) for k, values in CATEGORIES.items() for v in values])
    linked = gp.Set(m, "linked", domain=[e, e2], records=list(OFFSET))
    offset = gp.Parameter(m, "offset", domain=[e, e2], records=[(*k, v) for k, v in OFFSET.items()])
    beside = gp.Set(m, "beside", domain=[e, e2], records=NEXT_TO)

    pos = gp.Variable(m, "pos", "integer", e, description="house number of attribute e")
    at = gp.Variable(m, "at", "binary", [e, p], description="attribute e is in house p")
    right = gp.Variable(m, "right", "binary", [e, e2], description="e is to the right of its neighbour e2")
    pos.lo[e] = 1
    pos.up[e] = 5

    position = gp.Equation(m, "position", domain=e)
    position[e] = pos[e] == gp.Sum(p, p.val * at[e, p])
    one_house = gp.Equation(m, "one_house", domain=e)
    one_house[e] = gp.Sum(p, at[e, p]) == 1
    all_different = gp.Equation(m, "all_different", domain=[c, p])
    all_different[c, p] = gp.Sum(belongs[c, e], at[e, p]) <= 1
    relation = gp.Equation(m, "relation", domain=[e, e2])
    relation[linked[e, e2]] = pos[e] == pos[e2] + offset[e, e2]
    next_to = gp.Equation(m, "next_to", domain=[e, e2])
    next_to[beside[e, e2]] = pos[e] - pos[e2] == 2 * right[e, e2] - 1

    pos.fx["Milk"] = 3
    pos.fx["Norwegian"] = 1

    zebra = gp.Model(m, "zebra", equations=m.getEquations(), problem="MIP", sense=gp.Sense.FEASIBILITY)
    zebra.solve()
    assert zebra.status == gp.ModelStatus.OptimalGlobal

    house = pos.toDict()
    return {category: {v: round(house[v]) for v in values} for category, values in CATEGORIES.items()}


if __name__ == "__main__":
    print(solve())
