"""Slitherlink flown by five drones that visit the corners of the clues (slitherlink_puzzle_Drone-V2.py).

Smaller instance with an objective, see _drones.py.
"""

from _drones import fly


def solve():
    return fly(drones=5, count_dots=True, max_moves=360)


if __name__ == "__main__":
    print(solve())
