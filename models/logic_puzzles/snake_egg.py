"""Snake egg: a path between two cells whose left-over cells form groups of 1, 2, ... cells (snake_egg.py).

The rules say that the snake does not touch itself, but the upstream model has no constraint for this. The number of
arcs, which upstream minimizes, is the same for every solution. The circuit constraint is replaced by a flow.
"""

from _snake_egg import place_eggs


def solve():
    objective, cells = place_eggs(start=25, end=13)
    return {"objective": objective, "cells": cells}


if __name__ == "__main__":
    print(solve())
