"""All solutions of tower (skyscraper) puzzles (tower_puzzle_allsolutions.py).

Upstream stops after eleven of the many solutions of a 9 x 9 puzzle, which is too slow for the big-M model. Here the
3 x 3 puzzle that is commented out upstream and a 5 x 5 puzzle with eight solutions are enumerated.
"""

from _pool import all_solutions
from _tower import build, grid

CLUES = {
    "3x3": {"top": [2, 1, 2], "bottom": [2, 3, 1], "left": [2, 1, 2], "right": [2, 3, 1]},
    "5x5": {
        "top": [3, 2, 1, 3, 2],
        "bottom": [2, 3, 3, 1, 2],
        "left": [3, 2, 1, 3, 2],
        "right": [2, 3, 3, 1, 2],
    },
}


def solve():
    grids = {}
    for name, clues in CLUES.items():
        tower, x = build(**clues)
        grids[name] = sorted(grid(solution["x"]) for solution in all_solutions(tower, x))
    return grids


if __name__ == "__main__":
    print(solve())
