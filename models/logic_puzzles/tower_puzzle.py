"""Tower (skyscraper) puzzle of size 4 (tower_puzzle.py).

Upstream prints one solution; the puzzle has two, and both are listed here.
"""

from _pool import all_solutions
from _tower import build, grid


def solve():
    tower, x = build(top=[3, 2, 1, 2], bottom=[1, 2, 2, 3], left=[3, 2, 2, 1], right=[2, 1, 2, 3])
    return {"grids": sorted(grid(solution["x"]) for solution in all_solutions(tower, x))}


if __name__ == "__main__":
    print(solve())
