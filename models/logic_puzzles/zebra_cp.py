"""Zebra puzzle with one binary per house and attribute (zebra_CP.py)."""

import gamspy as gp

CATEGORIES = {
    "colors": ["Yellow", "Blue", "Red", "Ivory", "Green"],
    "nationalities": ["Norwegian", "Ukrainian", "Englishman", "Spaniard", "Japanese"],
    "drinks": ["Water", "Tea", "Milk", "Orange Juice", "Coffee"],
    "cigarettes": ["Kools", "Chesterfields", "Old Gold", "Lucky Strike", "Parliaments"],
    "pets": ["Fox", "Horse", "Snails", "Dog", "Zebra"],
}
SAME_HOUSE = [
    ("Englishman", "Red"),
    ("Spaniard", "Dog"),
    ("Coffee", "Green"),
    ("Ukrainian", "Tea"),
    ("Old Gold", "Snails"),
    ("Kools", "Yellow"),
    ("Lucky Strike", "Orange Juice"),
    ("Parliaments", "Japanese"),
]
NEXT_TO = [("Norwegian", "Blue"), ("Kools", "Horse"), ("Chesterfields", "Fox")]


def solve():
    m = gp.Container()
    h = gp.Set(m, "h", records=[f"h{k}" for k in range(1, 6)], description="houses from left to right")
    c = gp.Set(m, "c", records=list(CATEGORIES), description="categories")
    e = gp.Set(m, "e", records=[v for values in CATEGORIES.values() for v in values], description="attributes")
    e2 = gp.Alias(m, "e2", e)
    belongs = gp.Set(m, "belongs", domain=[c, e], records=[(k, v) for k, values in CATEGORIES.items() for v in values])
    same = gp.Set(m, "same", domain=[e, e2], records=SAME_HOUSE)
    beside = gp.Set(m, "beside", domain=[e, e2], records=NEXT_TO)

    x = gp.Variable(m, "x", "binary", [h, e], description="house h has attribute e")

    one_per_category = gp.Equation(m, "one_per_category", domain=[h, c])
    one_per_category[h, c] = gp.Sum(belongs[c, e], x[h, e]) == 1
    one_house = gp.Equation(m, "one_house", domain=e)
    one_house[e] = gp.Sum(h, x[h, e]) == 1
    same_house = gp.Equation(m, "same_house", domain=[h, e, e2])
    same_house[h, same[e, e2]] = x[h, e] == x[h, e2]
    next_to = gp.Equation(m, "next_to", domain=[h, e, e2])
    next_to[h, beside[e, e2]] = x[h.lag(1), e2] + x[h.lead(1), e2] >= x[h, e]
    green_right_of_ivory = gp.Equation(m, "green_right_of_ivory", domain=h)
    green_right_of_ivory[h] = x[h.lead(1), "Green"] == x[h, "Ivory"]

    x.fx["h3", "Milk"] = 1
    x.fx["h1", "Norwegian"] = 1

    zebra = gp.Model(m, "zebra", equations=m.getEquations(), problem="MIP", sense=gp.Sense.FEASIBILITY)
    zebra.solve()
    assert zebra.status == gp.ModelStatus.OptimalGlobal

    house = {e: h for (h, e), level in x.toDict().items() if level > 0.5}
    return {category: {v: int(house[v][1:]) for v in values} for category, values in CATEGORIES.items()}


if __name__ == "__main__":
    print(solve())
