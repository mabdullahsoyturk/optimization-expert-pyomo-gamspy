"""Fill a tic-tac-toe board of any size so that as few lines as possible have one colour (board-git.ipynb).

After the first solution upstream excludes it and solves again; both optima are zero on the 11 x 11 board.
"""

import gamspy as gp


def solve(size=11):
    m = gp.Container()
    i = gp.Set(m, "i", records=range(1, size + 1), description="rows and columns")
    j = gp.Alias(m, "j", i)
    lines = [f"row{k}" for k in range(1, size + 1)] + [f"col{k}" for k in range(1, size + 1)] + ["diagonal", "anti"]
    n = gp.Set(m, "n", records=lines, description="lines")
    span = range(1, size + 1)
    on = gp.Set(
        m,
        "on",
        domain=[n, i, j],
        records=[(f"row{a}", a, b) for a in span for b in span]
        + [(f"col{b}", a, b) for a in span for b in span]
        + [("diagonal", a, a) for a in span]
        + [("anti", a, size + 1 - a) for a in span],
    )
    old = gp.Parameter(m, "old", domain=[i, j], description="solution to exclude")
    seen = gp.Parameter(m, "seen", description="1 if there is a solution to exclude")

    x = gp.Variable(m, "x", "binary", [i, j], description="cell is white")
    white = gp.Variable(m, "white", "positive", n, description="line is all white")
    black = gp.Variable(m, "black", "positive", n, description="line is all black")
    white.up[n] = 1
    black.up[n] = 1

    white_up = gp.Equation(m, "white_up", domain=[n, i, j])
    white_up[on[n, i, j]] = white[n] <= x[i, j]
    white_low = gp.Equation(m, "white_low", domain=n)
    white_low[n] = white[n] >= gp.Sum(on[n, i, j], x[i, j]) - size + 1
    black_low = gp.Equation(m, "black_low", domain=n)
    black_low[n] = black[n] >= gp.Sum(on[n, i, j], 1 - x[i, j]) - size + 1
    black_up = gp.Equation(m, "black_up", domain=[n, i, j])
    black_up[on[n, i, j]] = black[n] <= 1 - x[i, j]
    half = gp.Equation(m, "half")
    half[...] = gp.Sum((i, j), x[i, j]) == size**2 // 2
    cut = gp.Equation(m, "cut")
    cut[...] = gp.Sum((i, j), old[i, j] * (1 - x[i, j]) + (1 - old[i, j]) * x[i, j]) >= seen

    board = gp.Model(
        m,
        "board",
        equations=m.getEquations(),
        problem="MIP",
        sense=gp.Sense.MIN,
        objective=gp.Sum(n, white[n] + black[n]),
    )
    objectives = []
    for _ in range(2):
        board.solve(options=gp.Options(relative_optimality_gap=0))
        assert board.status == gp.ModelStatus.OptimalGlobal
        objectives.append(board.objective_value)
        old[i, j] = gp.math.Round(x.l[i, j])
        seen[...] = 1
    return {"objective": objectives[0], "objectives": objectives}


if __name__ == "__main__":
    print(solve())
