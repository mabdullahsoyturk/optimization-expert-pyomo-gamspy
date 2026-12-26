"""A puzzle a day: eight pieces cover all of a calendar board but one date (A_Puzzle_A_Day_git.ipynb).

Upstream stops at one covering; here all coverings are enumerated.
"""

import gamspy as gp
from _pool import all_solutions

PIECES = {
    "U": ["X.X", "XXX"],
    "block": ["XXX", "XXX"],
    "N": ["XXX.", "..XX"],
    "Z": ["XX.", ".X.", ".XX"],
    "V": ["X..", "X..", "XXX"],
    "Y": [".X..", "XXXX"],
    "L": ["...X", "XXXX"],
    "P": ["XXX", ".XX"],
}
BOARD = [  # rows from the bottom, as upstream
    ["29", "30", "31"],
    ["22", "23", "24", "25", "26", "27", "28"],
    ["15", "16", "17", "18", "19", "20", "21"],
    ["8", "9", "10", "11", "12", "13", "14"],
    ["1", "2", "3", "4", "5", "6", "7"],
    ["Jul", "Aug", "Sep", "Oct", "Nov", "Dec"],
    ["Jan", "Feb", "Mar", "Apr", "May", "Jun"],
]


def orientations(piece):
    """All distinct rotations and reflections, as sorted cell tuples."""
    cells = [(a, b) for a, row in enumerate(piece) for b, mark in enumerate(row) if mark == "X"]
    found = set()
    for _ in range(4):
        cells = [(b, -a) for a, b in cells]
        for shape in (cells, [(a, -b) for a, b in cells]):
            low_a, low_b = min(a for a, _ in shape), min(b for _, b in shape)
            found.add(tuple(sorted((a - low_a, b - low_b) for a, b in shape)))
    return sorted(found)


def solve(date=("Sep", "4")):
    label = {(a, b): name for a, row in enumerate(BOARD) for b, name in enumerate(row)}
    places = {}
    for name, piece in PIECES.items():
        for shape in orientations(piece):
            for a, b in label:
                cells = [label.get((a + da, b + db)) for da, db in shape]
                if None not in cells and not {*cells} & {*date}:
                    places[f"{name}{len(places)}"] = (name, cells)

    m = gp.Container()
    c = gp.Set(m, "c", records=list(label.values()), description="fields of the board")
    p = gp.Set(m, "p", records=list(PIECES), description="pieces")
    k = gp.Set(m, "k", records=list(places), description="oriented placements that leave the date free")
    of = gp.Set(m, "of", domain=[k, p], records=[(key, name) for key, (name, _) in places.items()])
    covers = gp.Set(m, "covers", domain=[k, c], records=[(key, cell) for key, (_, cs) in places.items() for cell in cs])

    lay = gp.Variable(m, "lay", "binary", k)
    once = gp.Equation(m, "once", domain=p)
    once[p] = gp.Sum(of[k, p], lay[k]) == 1
    no_overlap = gp.Equation(m, "no_overlap", domain=c)
    no_overlap[c] = gp.Sum(covers[k, c], lay[k]) <= 1

    puzzle = gp.Model(m, "puzzle", equations=m.getEquations(), problem="MIP", sense=gp.Sense.FEASIBILITY)
    solutions = [[key for (key,), v in s["lay"].items() if v > 0.5] for s in all_solutions(puzzle, lay)]
    for chosen in solutions:
        covered = [cell for key in chosen for cell in places[key][1]]
        assert len(covered) == len(set(covered)) == len(label) - 2 and not {*covered} & {*date}
    return {"solutions": len(solutions), "example": {places[key][0]: places[key][1] for key in solutions[0]}}


if __name__ == "__main__":
    print(solve())
