"""IBM Ponder This, March 2024: smallest sequence of composite numbers (Prime_IBM_sequence_March2024.ipynb).

Choose n increasing composite numbers starting with 6, consecutive ones at most n-1 apart, with the least sum. Upstream
has one integer variable per position; here a binary tells whether a number is chosen, and a counter of the numbers
chosen so far enforces the gaps.
"""

import gamspy as gp


def solve(limit=10000):
    prime = [False, False] + [True] * (limit - 2)
    for d in range(2, int(limit**0.5) + 1):
        if prime[d]:
            prime[d * d :: d] = [False] * len(prime[d * d :: d])
    composite = [v for v in range(6, limit) if not prime[v]]

    m = gp.Container()
    v = gp.Set(m, "v", records=composite, description="composite numbers")
    w = gp.Alias(m, "w", v)
    n = gp.Parameter(m, "n", description="length of the sequence")
    reach = gp.Set(m, "reach", domain=[v, w], description="w is the largest composite number up to v + n - 1")

    pick = gp.Variable(m, "pick", "binary", v)
    count = gp.Variable(m, "count", "positive", v, description="numbers chosen up to v")
    pick.fx["6"] = 1
    count.up[v] = n
    counting = gp.Equation(m, "counting", domain=v)
    counting[v] = count[v] == count[v.lag(1)] + pick[v]
    total = gp.Equation(m, "total")
    total[...] = gp.Sum(v, pick[v]) == n
    gap = gp.Equation(m, "gap", domain=v, description="unless v ends the sequence another number follows")
    gap[v] = n * gp.Sum(reach[v, w], count[w] - count[v]) >= n - count[v]
    span = gp.Equation(m, "span", domain=v)
    span[v].where[v.val - 6 > gp.math.sqr(n - 1)] = pick[v] == 0
    sequence = gp.Model(
        m,
        "sequence",
        equations=m.getEquations(),
        problem="MIP",
        sense=gp.Sense.MIN,
        objective=gp.Sum(v, v.val * pick[v]),
    )
    results = {}
    for length in (1000, 2024):
        n[...] = length
        count.up[v] = n
        records, k = [], 0
        for number in composite:
            while k + 1 < len(composite) and composite[k + 1] <= number + length - 1:
                k += 1
            records.append((number, composite[k]))
        reach.setRecords(records)
        sequence.solve(options=gp.Options(relative_optimality_gap=0))
        assert sequence.status == gp.ModelStatus.OptimalGlobal
        chosen = [int(k) for k, level in pick.toDict().items() if level > 0.5]
        results[str(length)] = {"sum": sum(chosen), "last": chosen[-1]}
    return results


if __name__ == "__main__":
    print(solve())
