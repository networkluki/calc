# Changelog

All notable changes to `calc` are documented in this file.

The version scheme is `MAJOR.MEDIUM.MINOR`:

- **MAJOR** — large / breaking changes
- **MEDIUM** — medium-sized feature changes
- **MINOR** — small changes and fixes

## [1.0.0] - 2026-12-06

### Added

- `calc` command for Linux and Windows (`calc.cmd` launcher), built on SymPy
  (1.11 or newer) and Python 3.8 or newer.
- Output that echoes the expression with the spacing of the input
  (`5 + 5 = 10`, `5+5=10`); exact results with a decimal approximation
  (`=` for terminating decimals, `≈` otherwise); exact decimal arithmetic for
  decimal input (`0.1 + 0.2 = 0.3`).
- Equations, inequalities, systems (`;`), differential equations with prime
  notation and initial values, and recurrences.
- Calculator syntax: `^`, implicit multiplication, postfix `!`, `%`, `°`,
  `50% of 200`, `√ ∛ ∜` and other Unicode operators, `i` as the imaginary unit,
  variables and functions with `:=`, `ans`.
- 500 functions in 42 areas, from arithmetic and percentages to number theory,
  group and Galois theory, calculus, transforms, differential geometry,
  statistics and hypothesis tests, linear programming (exact simplex), control
  theory, information theory, finance, cryptography (educational) and machine
  learning. `--list [WORD]` shows each with an example.
- Options `-n`, `-p`, `-q`, `-t`, `-l`, `-V`; interactive prompt in a terminal;
  one expression per line from standard input otherwise.
- Safe evaluation without `eval`: allowlist AST evaluator, no attribute access,
  no strings to SymPy's parser; limits on input length, bracket depth, exact
  result size, factorials, matrix and list sizes, plus a per-statement timeout.
- `test_calc.py`: every documented example, security, limit and CLI tests.
