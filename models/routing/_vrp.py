"""Vehicle routing model with one circuit per vehicle, shared by the CVRP notebooks.

x[i, j, c]    vehicle c drives from i to j
assign[n, c]  node n is on the route of vehicle c
used[c]       vehicle c is used

Circuits are modelled with degree constraints and subtour cuts, see _routing.py.
"""

import gamspy as gp
from _routing import SubtourCuts, cycles, distances, load_nodes, solve_with_cuts, used_arcs


class VehicleRouting:
    def __init__(self, data, count, vehicles, max_arc=None, skip=()):
        nodes = load_nodes(data, count, skip)
        depot = next(iter(nodes))
        distance = distances(nodes)
        arcs = [(i, j, d) for (i, j), d in distance.items() if max_arc is None or d < max_arc]

        self.m = m = gp.Container()
        self.n = n = gp.Set(m, "n", records=list(nodes), description="nodes, the first one is the depot")
        i, j, k = gp.Alias(m, "i", n), gp.Alias(m, "j", n), gp.Alias(m, "k", n)
        self.c = c = gp.Set(m, "c", records=list(vehicles), description="vehicles")
        self.arc = arc = gp.Set(m, "arc", domain=[n, n], records=[a[:2] for a in arcs], description="allowed arcs")
        self.dist = gp.Parameter(m, "dist", domain=[n, n], records=[(*a, d) for a, d in distance.items()])
        self.demand = gp.Parameter(m, "demand", domain=n, records=[(a, v[2]) for a, v in nodes.items()])
        self.cuts = SubtourCuts(m, n, [a for a in arcs if depot not in a[:2]])
        s, member = self.cuts.s, self.cuts.member

        self.x = x = gp.Variable(m, "x", type="binary", domain=[n, n, c], description="arc is used by the vehicle")
        self.assign = assign = gp.Variable(
            m, "assign", type="binary", domain=[n, c], description="node is on the route"
        )
        self.used = used = gp.Variable(m, "used", type="binary", domain=c, description="vehicle is used")

        leave = gp.Equation(m, "leave", domain=[n, c])
        leave[n, c] = gp.Sum(arc[n, j], x[n, j, c]) == assign[n, c]
        enter = gp.Equation(m, "enter", domain=[n, c])
        enter[n, c] = gp.Sum(arc[i, n], x[i, n, c]) == assign[n, c]
        start = gp.Equation(m, "start", domain=c, description="routes start at the depot")
        start[c] = assign[depot, c] == used[c]
        only_used = gp.Equation(m, "only_used", domain=[n, c])
        only_used[n, c] = assign[n, c] <= used[c]
        subtour = gp.Equation(m, "subtour", domain=[self.cuts.s, n, c])
        subtour[s, k, c].where[member[s, k]] = (
            gp.Sum(arc[i, j].where[member[s, i] & member[s, j]], x[i, j, c])
            <= gp.Sum(member[s, i], assign[i, c]) - assign[k, c]
        )

        self.route_length = gp.Sum(arc[i, j], self.dist[i, j] * x[i, j, c])
        self.total_distance = gp.Sum([arc[i, j], c], self.dist[i, j] * x[i, j, c])
        self.depot = depot
        self.nodes = nodes
        self.vehicles = list(vehicles)
        self.models = 0
        self.common = None  # equations shared by all objectives, if there are several

    def every_node_is_visited(self):
        """Every node is visited by at least one vehicle."""
        visit = gp.Equation(self.m, "visit", domain=self.n)
        visit[self.n] = gp.Sum(self.c, self.assign[self.n, self.c]) >= 1

    def capacity_limit(self, capacity):
        n, c = self.n, self.c
        cap = gp.Parameter(self.m, "cap", domain=c, records=list(capacity.items()))
        load = gp.Equation(self.m, "load", domain=c)
        load[c] = gp.Sum(n, self.demand[n] * self.assign[n, c]) <= cap[c]

    def subtours(self):
        arcs = used_arcs(self.x)
        found = [cycle for c in self.vehicles for cycle in cycles([a[:2] for a in arcs if a[2] == c])]
        return [cycle for cycle in found if self.depot not in cycle]

    def minimize(self, objective, extra=()):
        """Minimize the objective over the equations in `common` (default: all equations) and `extra`."""
        self.models += 1
        vrp = gp.Model(
            self.m,
            f"vrp{self.models}",
            equations=[*(self.common or self.m.getEquations()), *extra],
            problem="MIP",
            sense="min",
            objective=objective,
        )
        solve_with_cuts(vrp, self.cuts, self.subtours)
        routes = {}
        for c in self.vehicles:
            for cycle in cycles([a[:2] for a in used_arcs(self.x) if a[2] == c]):
                at = cycle.index(self.depot)
                routes[c] = cycle[at:] + cycle[:at]
        return {"objective": round(vrp.objective_value), "routes": routes}
