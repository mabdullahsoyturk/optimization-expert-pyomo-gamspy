"""Snake egg puzzles for several pairs of end cells (snake_egg_modular.py).

Upstream draws up to 100 random pairs and draws a picture for the ones that have a solution. Here six of these pairs
are fixed; the result tells which can be solved.
"""

from _snake_egg import place_eggs

PAIRS = [(25, 27), (3, 17), (33, 32), (26, 20), (31, 23), (14, 33)]


def solve():
    return {"arcs": {f"{start}-{end}": place_eggs(start, end)[0] for start, end in PAIRS}}


if __name__ == "__main__":
    print(solve())
