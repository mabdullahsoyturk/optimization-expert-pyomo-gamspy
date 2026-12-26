"""Slitherlink flown by two drones that follow the edges around the clues (slitherlink_puzzle_Drone.py).

Smaller instance with an objective, see _drones.py.
"""

from _drones import fly


def solve():
    return fly(drones=2, count_dots=False, max_moves=1000)


if __name__ == "__main__":
    print(solve())
