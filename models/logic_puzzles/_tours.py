"""Find the closed tours in a set of arcs."""


def tours(arcs):
    """Node lists of the cycles in `arcs`, a list of (i, j) with at most one arc into and out of every node."""
    after, seen, found = dict(arcs), set(), []
    for start in after:
        if start in seen:
            continue
        walk, node = [], start
        while node in after and node not in seen:
            seen.add(node)
            walk.append(node)
            node = after[node]
        if node in walk:
            found.append(walk[walk.index(node) :])
    return found
