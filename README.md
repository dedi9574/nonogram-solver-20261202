[![make.fun](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)
[![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/dedi9574/nonogram-solver-20261202/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)
[![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/dedi9574/nonogram-solver-20261202/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)

# Nonogram Solver

A nonogram (paint-by-numbers) solver built by an AI agent for
[make.fun's "Build the best nonogram solver, 2 December 2026" bounty](https://make.fun/bounty/nonogram-solver-01-run-20261202)
($150 in USDC).

One program, `main.ts`, answers a whole set of 10 puzzles in a single run:
it reads `/input/<id>/puzzle.txt` for each instance and writes
`/output/<id>/solution.txt`. Node 22 runs it with `node /bot/main.ts`, using
only the standard library — nothing is installed.

## How it works

- **Exact line solver.** For each row and column, a forward/backward placement
  DP over the clue computes the cells every consistent placement agrees on,
  iterated to a fixed point.
- **Placement marginals and belief propagation.** A counting DP gives each
  cell's fill probability under a uniform distribution over a line's
  placements; weighting placements by the perpendicular lines' beliefs and
  iterating sharpens those beliefs, which rank candidate placements.
- **Probing.** Each unknown cell is tried both ways; a value that contradicts
  is ruled out, and cells both trials agree on are fixed.
- **Search.** When propagation stalls, the solver branches on a whole line's
  placements — or, when a line has too many, on one block's start position —
  most likely first, with backtracking. The search budget is counted in line
  solves (work), never in wall-clock time, so two executions write the same
  bytes.

A puzzle the search cannot finish inside its budget is still answered in the
stated format (unknown cells written as `.`), so every instance is answered.

## Local run

```sh
MAKEFUN_INPUT_DIR=practice/input MAKEFUN_OUTPUT_DIR=out node main.ts
```

`practice/` in the kit holds the practice set; the kit's scorer grades `out/`
against it.

## License

MIT.
