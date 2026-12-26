"""Graphs used by several notebooks, written out so that networkx is not needed. Nodes are numbered from 1."""


def turan_graph():
    """Edges of the Turan graph T(8, 3): two nodes are connected unless they are in the same part."""
    parts = [(1, 2), (3, 4, 5), (6, 7, 8)]
    return [(a, b) for k, p in enumerate(parts) for q in parts[k + 1 :] for a in p for b in q]


def binomial_tree(order):
    """Edges of the binomial tree with 2**order nodes: a node is connected to the one without its lowest bit."""
    return [((n & (n - 1)) + 1, n + 1) for n in range(1, 2**order)]


def pappus_graph():
    """Edges of the Pappus graph from its LCF notation [5, 7, -7, 7, -7, -5]^3."""
    jumps = [5, 7, -7, 7, -7, -5] * 3
    edges = {tuple(sorted((k, (k + 1) % 18))) for k in range(18)}
    edges |= {tuple(sorted((k, (k + jump) % 18))) for k, jump in enumerate(jumps)}
    return sorted((a + 1, b + 1) for a, b in edges)


def dodecahedral_graph():
    """Edges of the graph of the dodecahedron, LCF notation [10, 7, 4, -4, -7, 10, -4, 7, -7, 4]^2, nodes from 0."""
    jumps = [10, 7, 4, -4, -7, 10, -4, 7, -7, 4] * 2
    edges = {tuple(sorted((k, (k + 1) % 20))) for k in range(20)}
    edges |= {tuple(sorted((k, (k + jump) % 20))) for k, jump in enumerate(jumps)}
    return sorted(edges)
