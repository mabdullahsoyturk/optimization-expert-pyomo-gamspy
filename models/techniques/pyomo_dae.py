"""Heat conduction in a slab, a cylinder and a sphere by finite differences (Pyomo_dae.ipynb).

dT/dt = d2T/dr2 + (k/r) dT/dr with k = 0, 1, 2, T(0, r) = 0, T(t, 1) = 1 and dT/dr(t, 0) = 0. The grid has 20 central
steps in r and 50 backward steps in t. Pyomo.dae writes no difference equation for dT/dr at r = 0, so upstream the
symmetry condition does not reach T; here the forward difference quotient is used at r = 0. The slab uses forward
differences upstream, which leave even more temperatures free, and gets the scheme of the other two here.
"""

import gamspy as gp


def solve(steps_r=20, steps_t=50, final_time=2):
    m = gp.Container()
    t = gp.Set(m, "t", records=range(steps_t + 1), description="times")
    r = gp.Set(m, "r", records=range(steps_r + 1), description="radii")
    dt, dr = final_time / steps_t, 1 / steps_r
    k = gp.Parameter(m, "k", description="0: slab, 1: cylinder, 2: sphere")

    temp = gp.Variable(m, "temp", domain=[t, r], description="temperature")
    temp.fx[t, r].where[(r.val == steps_r) & (t.val > 0)] = 1
    temp.fx["0", r] = 0
    inner = (t.val > 0) & (r.val > 0) & (r.val < steps_r)
    pde = gp.Equation(m, "pde", domain=[t, r])
    slope = (temp[t, r.lead(1)] - temp[t, r.lag(1)]) / (2 * dr)
    pde[t, r].where[inner] = (temp[t, r] - temp[t.lag(1), r]) / dt == (
        temp[t, r.lead(1)] - 2 * temp[t, r] + temp[t, r.lag(1)]
    ) / dr**2 + k / (r.val * dr) * slope
    symmetry = gp.Equation(m, "symmetry", domain=t)
    symmetry[t].where[t.val > 0] = temp[t, "1"] == temp[t, "0"]
    heat = gp.Model(m, "heat", equations=m.getEquations(), problem="LP", sense=gp.Sense.FEASIBILITY)

    result = {}
    for geometry, factor in (("planar", 0), ("cylindrical", 1), ("spherical", 2)):
        k[...] = factor
        heat.solve()
        assert heat.status == gp.ModelStatus.OptimalGlobal
        level = temp.toDict()
        result[geometry] = {f"{a * dt:g}": [level[str(a), str(b)] for b in (0, 5, 10, 15)] for a in (5, 25)}
    return result


if __name__ == "__main__":
    print(solve())
