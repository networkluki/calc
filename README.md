# calc

`calc` is a command-line calculator and computer algebra tool. It prints the
expression with its result, spaced the way you typed it:

```text
$ calc 5 + 5
5 + 5 = 10
$ calc 5+5
5+5=10
$ calc 'x^2 - 5x + 6 = 0'
x^2 - 5x + 6 = 0  =>  x = 2 or x = 3
```

Arithmetic is exact (fractions, roots and constants stay exact, with a decimal
approximation beside them). Beyond arithmetic it solves equations, inequalities,
systems, differential equations and recurrences, and has 500 functions covering
the areas listed under [Coverage](#coverage). It runs on Linux and Windows with
the same Python script; Windows uses a small `calc.cmd` launcher.

Requires Python 3.8 or newer and [SymPy](https://www.sympy.org/) 1.11 or newer
(`galois_group` and `solvable_by_radicals` need 1.12). Tested on Linux with
Python 3.8, 3.9, 3.11 and 3.13 and SymPy 1.11.1, 1.12, 1.13.3 and 1.14.0.
**Not tested on Windows.**

## Files

| File | Purpose |
| --- | --- |
| `calc.py` | The command itself (all platforms) |
| `calc.cmd` | Windows launcher: runs `calc.py` with `py -3` |
| `test_calc.py` | Unit, security and command-line tests |

## Installation on Linux

Install SymPy from the distribution (Debian 12 ships 1.11.1, Debian 13 1.13.3,
Arch 1.14.0):

```bash
sudo apt install python3-sympy
```

```bash
sudo pacman -S python-sympy
```

Check that the name `calc` is free. Debian's `calc` package (formerly `apcalc`,
an arbitrary-precision calculator) also installs `/usr/bin/calc`; a copy in
`~/.local/bin` takes precedence only if that directory comes first in `PATH`.

```bash
command -v calc || echo "calc is free"
```

Install for the current user (no root needed):

```bash
install -D -m 0755 python/calc/calc.py ~/.local/bin/calc
```

`~/.local/bin` must be on `PATH`. Debian's default `~/.profile` adds it at login
if the directory exists; on Arch add it yourself if `command -v calc` finds
nothing after a new login:

```bash
echo 'export PATH="$HOME/.local/bin:$PATH"' >> ~/.bashrc
```

The script runs with `/usr/bin/env python3`, so SymPy must be installed for that
interpreter. The installed file is a copy; reinstall after updating the
repository.

## Installation on Windows

Install Python 3 from python.org with the `py` launcher (default option), then
SymPy:

```powershell
py -3 -m pip install --user sympy
```

Copy `calc.cmd` and `calc.py` into one folder, for example `%USERPROFILE%\bin`,
keep the two files together, and add the folder to your user `Path`: Start →
*Edit environment variables for your account* → `Path` → *Edit* → *New*.

**The name `calc` belongs to the Windows Calculator** (`C:\Windows\System32\calc.exe`),
and the system `Path` is searched before the user `Path`, so typing `calc` opens
the Calculator app. Either type the launcher's full name:

```powershell
calc.cmd 5+5
```

or, in PowerShell, define a function, which takes precedence over programs with
the same name ([about_Command_Precedence](https://learn.microsoft.com/powershell/module/microsoft.powershell.core/about/about_command_precedence)).
It calls Python directly, without `cmd.exe` in between:

```powershell
function calc { py -3 "$env:USERPROFILE\bin\calc.py" @args }
```

To keep it, add that line to your profile (`notepad $PROFILE`). Profiles are
scripts: under the default execution policy of Windows client versions
(`Restricted`) they are not loaded, and allowing them is a security decision
of its own.

## Usage

```text
calc [-h] [-n] [-p N] [-q] [-t SEC] [-l] [-V] [expression ...]
```

| Option | Meaning |
| --- | --- |
| `-n`, `--numeric` | Show decimal approximations instead of exact results |
| `-p`, `--precision N` | Significant digits of approximations, 1–1000 (default 15) |
| `-q`, `--quiet` | Print only the result, without the expression |
| `-t`, `--timeout SEC` | Time limit per statement in seconds, `0` = none (default 30) |
| `-l`, `--list [WORD ...]` | List functions with an example each; words filter the list |
| `-V`, `--version` | Show the version |
| `-h`, `--help` | Show help with examples |

Options must come before the expression: the first argument that is not an
option starts it, so `calc -5 + 3` works, and `calc 1 -q` computes `1 - q`.
Use `--` to end the options explicitly.

Without an expression, `calc` starts an interactive prompt when run in a
terminal (commands: `help`, `list [WORD]`, `vars`, `clear`, `quit`; Ctrl+D
also quits), and otherwise evaluates one line at a time from standard input:

```bash
printf '%s\n' 'a := 3' 'a^2 + 1' | calc -q
```

### Quoting

The shell sees the expression before `calc` does. In bash, quote anything with
`* ( ) < > | & ; ! '` or `[ ]` in it, preferably with single quotes:
`calc '2*(3+4)'`. The interactive prompt and standard input need no quoting.

On Windows, `^` is the escape character of `cmd.exe`: in Command Prompt quote
the expression (`calc.cmd "2^10"`) or write `**` or `pow(2, 10)` instead. When
PowerShell runs `calc.cmd`, it passes arguments without quotes to `cmd.exe`, so
a `^` can be lost there as well; the PowerShell function above avoids
`cmd.exe`. Because `calc` prints the expression it received, a lost character
shows in the output (`calc.cmd 2^10` prints `210` instead of `2^10=1024`).

### Output

| Result | Shown as |
| --- | --- |
| Integer, or exact and equal to the input | `2^100=1267650600228229401496703205376` |
| Exact with a terminating decimal | `3/4 + 1/2 = 5/4 = 1.25` |
| Exact, irrational or repeating decimal | `sqrt(72)=6*sqrt(2)≈8.48528137423857` |
| Input with decimals | `0.1 + 0.2 = 0.3` (exact decimal arithmetic, no binary rounding) |
| Equation, inequality, system | `2x + 3 = 7  =>  x = 2` |
| Several named values | `t = 2.30407373153913, df = 4, p = 0.0825682967457738` |
| Integer with more than 20,000 digits | `factorial(10^5)=456,574-digit integer≈2.82422940796035e+456573` |

`≈` becomes `~` when the output encoding cannot represent it. `-q` prints the
part after `expression =`; with `-n -q` only the number is left.

### Syntax

| Write | Meaning |
| --- | --- |
| `+ - * / ^` (or `**`) `//` | Arithmetic; `^` is power |
| `2x`, `3(x+1)`, `2pi r`, `(a)(b)` | Implicit multiplication |
| `5!`, `20%`, `30°` | Factorial, percent (`/100`), degrees (`*pi/180`) |
| `50% of 200`, `17 % 5` | Percentage of a value; `%` between numbers is modulo |
| `√2`, `∛27`, `∜16`, `×`, `÷`, `−`, `²`, `³`, `π`, `≤`, `≥`, `≠` | Unicode forms |
| `pi`, `e`, `i` (or `I`), `oo` | Constants; `i` is the imaginary unit, so use `k` or `n` as an index |
| `0b1010`, `0x1f`, `0o17`, `1e-5`, `1_000` | Number literals |
| `[1, 2, 3]`, `[[1, 2], [3, 4]]`, `{1, 2}` | Lists, matrices (`*` is matrix product), sets |
| `<`, `<=`, `==`, `!=`, `and`, `or`, `not`, `&`, `\|`, `~` | Comparisons and logic |
| `a := 5`, `f(x) := x^2 + 1`, `ans` | Variables, functions, previous result |
| `x^2 = 4`, `3x - 1 > 5`, `x + y = 3; x - y = 1` | Equation, inequality, system |
| `y'' + y = 0`, `y' = y; y(0) = 2` | Differential equation with initial values |
| `a(n) = 2a(n-1); a(0) = 3` | Recurrence |
| `stmt; stmt; ...` | Several statements; variables carry over |
| `"text"` | Only as an argument to functions that take text (`len`, `from_base`) |

A single letter followed by `(` that is not a function, such as `f(x)` in
`diff(f(x), x)`, is an unknown function. Names are case-sensitive.

### Examples

```text
$ calc 3/4 + 1/6
3/4 + 1/6 = 11/12 ≈ 0.916666666666667
$ calc 'mixed(7/3)'
mixed(7/3)=2 1/3
$ calc '25% of 80'
25% of 80 = 20
$ calc 'change(80, 100)'
change(80, 100) = 25%
$ calc 'x^2 + 1 = 0'
x^2 + 1 = 0  =>  no real solution; complex: x = -I or x = I
$ calc '3x - 1 > 5'
3x - 1 > 5  =>  x > 2
$ calc 'sin(30°)'
sin(30°)=1/2=0.5
$ calc 'prob(die() + die() == 7)'
prob(die() + die() == 7) = 1/6 ≈ 0.166666666666667
$ calc 'factor(360)'
factor(360)=2^3*3^2*5
$ calc 'diff(sin(x) x^2, x)'
diff(sin(x) x^2, x) = x^2*cos(x) + 2*x*sin(x)
$ calc 'integrate(e^-x, x, 0, oo)'
integrate(e^-x, x, 0, oo) = 1
$ calc "y' = y; y(0) = 2"
y' = y; y(0) = 2  =>  y(x) = 2*exp(x)
$ calc 'inv([[1, 2], [3, 4]])'
inv([[1, 2], [3, 4]]) = [[-2, 1], [3/2, -1/2]]
$ calc 'ttest([5.1, 4.9, 5.6, 5.8, 6.0], 5)'
ttest([5.1, 4.9, 5.6, 5.8, 6.0], 5) = t = 2.30407373153913, df = 4, p = 0.0825682967457738
$ calc 'lp_max(3x + 2y, [x + y <= 4, x + 3y <= 6, x >= 0, y >= 0])'
lp_max(3x + 2y, [x + y <= 4, x + 3y <= 6, x >= 0, y >= 0]) = max = 12, x = 4, y = 0
$ calc 'pmt(0.5%, 120, 100000)'
pmt(0.5%, 120, 100000) = 1110.20501941649
$ calc 'r := 2; pi r^2'
pi r^2 = 4*pi ≈ 12.5663706143592
```

Run `calc --list` for every function with its signature and an example, or
`calc --list WORD` to search (`calc --list matrix`, `calc --list test`).

## Coverage

What can be computed is covered by functions; theory that consists of
definitions and proofs rather than calculations is not. The function names
below are a summary; `calc --list` has all of them.

| Area | Functions (selection) |
| --- | --- |
| **1. Basic mathematics** | |
| Arithmetic | `+ - * /`, `abs`, `round`, `floor`, `ceil`, `mod`, `divmod`, `max`, `min`, `sum`, `prod` |
| Fractions and decimals | `fraction`, `mixed`, `numer`, `denom`, `approx`, `recurring` |
| Percentages and interest | `20%`, `50% of 200`, `percent`, `change`, `simple_interest`, `compound`, `cont_compound` |
| Powers and roots | `^`, `sqrt`, `cbrt`, `root`, `exp`, `pow` |
| Pre-algebra and algebra | variables, `:=`, equations, inequalities, `simplify`, `expand`, `factor`, `solve`, `subs`, `apart`, `complete_square`, `discriminant`, `polydiv` |
| Geometry | `area_circle`, `area_triangle`, `heron`, `area_trapezoid`, `area_regular_polygon`, `angle_sum`, `hypot`, `vol_sphere`, `vol_cylinder`, `vol_cone`, `vol_pyramid` |
| Trigonometry | `sin` … `atanh`, `atan2`, `deg`, `rad`, `law_cos`, `law_sin`, `trigsimp` |
| Functions and graphs | `domain`, `range_of`, `inverse`, `compose`, `table`, `plot` (text), `slope`, `tangent`, `intersect` |
| Logarithms | `log`, `ln`, `lg`, `log2`, `expand_log`, `logcombine` |
| Probability | `die`, `coin`, `prob`, `expect`, distributions (see 5) |
| Statistics | `mean`, `median`, `mode`, `var`, `std`, `quantile`, `quartiles`, `iqr`, `zscore`, `freq`, `summary` |
| Combinatorics | `factorial`, `ncr`, `npr`, `multinomial`, `catalan`, `stirling1`, `stirling2`, `bell`, `partitions`, `derangements`, `combinations`, `permutations` |
| **2. Pure mathematics** | |
| Number theory | `isprime`, `primes`, `factorint`, `divisors`, `gcd`, `lcm`, `egcd`, `totient`, `mobius`, `invmod`, `powmod`, `crt`, `congruence`, `legendre`, `jacobi`, `primitive_root`, `dlog` |
| Abstract algebra, groups, rings, fields | `perm`, `cycles`, `symmetric_group`, `dihedral_group`, `group`, `order`, `is_abelian`, `is_solvable`, `center`, `factor_mod`, `is_irreducible`, `minpoly` |
| Galois theory | `galois_group`, `solvable_by_radicals` (degree ≤ 6) |
| Linear algebra | see 8 |
| Set theory | `{…}`, `interval`, `union`, `intersect`, `difference`, `complement`, `powerset`, `cartesian`, `card`, `is_subset`, `measure` |
| Mathematical logic, Boolean algebra | `and or not & \| ~`, `implies`, `iff`, `xor`, `truth_table`, `simplify_logic`, `to_cnf`, `to_dnf`, `satisfiable`, `is_tautology`, `entails` (propositional logic) |
| Topology | `closure`, `interior`, `boundary`, `is_open`, `is_closed`, `is_compact` (subsets of ℝ), `euler_char` |
| Graph theory, discrete mathematics | `shortest_path`, `mst`, `components`, `is_bipartite`, `is_tree`, `euler_path`, `chromatic_number`, `walks`, `clustering` |
| Order theory | `relation_props`, `transitive_closure`, `hasse` |
| Recursion theory | `ackermann`, `dfa` (see 7) |
| Category theory, proof theory, model theory | **Not covered** (no calculations; `entails` and `satisfiable` cover propositional semantics only) |
| **3. Analysis** | |
| Differential and integral calculus, real analysis | `diff`, `integrate`, `nintegrate`, `limit`, `limit_left`, `limit_right`, `series`, `taylor`, `summation`, `singularities`, `is_continuous` |
| Complex analysis | `re`, `im`, `conj`, `arg`, `polar`, `rect`, `residue`, `roots_of_unity` |
| Fourier and harmonic analysis | `fourier_series`, `fourier`, `ifourier`, `laplace`, `ilaplace`, `dft`, `idft` |
| Functional analysis, measure theory | `inner`, `l2norm` (L² on an interval), `measure` (Lebesgue measure of subsets of ℝ); otherwise **not covered** |
| Vector and multivariable calculus | `grad`, `divergence`, `curl`, `laplacian`, `jacobian`, `hessian`, `line_integral`, `critical_points` |
| Differential equations, PDEs | `y'' + y = 0` syntax, `dsolve`, `pdsolve` (first-order), `rsolve`, `ode_euler`, `ode_rk4` |
| Calculus of variations | `euler_lagrange` |
| Dynamical systems, chaos | `iterate`, `fixed_points`, `equilibria`, `logistic_map`, `lyapunov` |
| **4. Geometry** | |
| Euclidean, analytic | `distance`, `midpoint`, `line`, `circle`, `angle`, `triangle`, `area_polygon`, `perimeter` |
| Differential, Riemannian | `curvature`, `arc_length`, `christoffel`, `scalar_curvature`, `gaussian_curvature` |
| Algebraic, projective | `groebner`, `resultant`, `homogeneous`, `dehomogenize`, `cross_ratio` |
| Spherical, hyperbolic | `haversine`, `spherical_excess`, `hyperbolic_distance`, `hyperbolic_area` |
| Fractal, computational, convex | `similarity_dim`, `mandelbrot`, `convex_hull`, `point_in_polygon`, `closest_pair`, `is_convex_polygon`, `is_convex` |
| Symplectic | `hamilton` (Hamilton's equations), `poisson` (Poisson bracket) |
| **5. Statistics and probability** | |
| Descriptive | see 1 |
| Inferential, hypothesis testing | `ci_mean`, `ci_prop`, `ttest`, `ttest2`, `ztest`, `chi2_test`, `binom_test` |
| Bayesian | `bayes`, `bayes_test`, `beta_update` |
| Probability theory | random variables `die`, `coin`, `binomial_rv`, `poisson_rv`, `geometric_rv`, `normal_rv`, `uniform_rv`, `exponential_rv`; `prob`, `expect`; `normal_cdf`/`pdf`/`inv`, `t_cdf`/`inv`, `chi2_cdf`/`inv`, `binom_pmf`/`cdf`, `poisson_pmf`/`cdf` |
| Regression, time series, multivariate | `linreg`, `polyfit`, `expfit`, `corr`, `spearman`, `cov`, `cov_matrix`, `corr_matrix`, `moving_average`, `ema`, `autocorr`, `differences`, `trend` |
| Stochastic processes, Markov chains, Monte Carlo | `markov`, `stationary`, `random_walk`, `gamblers_ruin`, `poisson_process`, `mc_pi`, `mc_integrate`, `random`, `randint`, `seed` |
| **6. Applied mathematics** | |
| Numerical analysis | `newton`, `bisection`, `nsolve`, `nroots`, `trapezoid`, `simpson`, `nderiv`, `ode_euler`, `ode_rk4` |
| Optimization, linear and nonlinear programming | `minimize`, `maximize`, `lagrange`, `lp_max`, `lp_min` (exact simplex), `gradient_descent` |
| Operations research, game theory, decision theory | `pure_nash`, `zero_sum`, `ev`, `maximin`, `maximax`, `minimax_regret`, `hurwicz`, `laplace_criterion`, `eoq` |
| Queueing theory | `mm1`, `mmc` |
| Control theory | `poles`, `zeros`, `is_stable`, `routh`, `step_response`, `impulse_response`, `dc_gain`, `feedback` |
| Information theory | `entropy`, `binary_entropy`, `cross_entropy`, `kl_div`, `mutual_info`, `bsc_capacity`, `self_info` |
| Financial and actuarial mathematics | `fv`, `pv`, `pmt`, `npv`, `irr`, `cagr`, `effective_rate`, `real_rate`, `amortization`, `annuity_pv`, `net_premium`, `expected_loss` |
| Modelling, mathematical biology, economics | `exp_growth`, `logistic`, `half_life`, `doubling_time`, `lotka_volterra`, `hardy_weinberg`, `r0`, `herd_immunity`, `elasticity`, `equilibrium`, `marginal` |
| **7. Computer science mathematics** | |
| Boolean algebra | see 2 |
| Binary and modular arithmetic | `bin`, `oct`, `hex`, `base`, `from_base`, `popcount`, `bitlen`, `twos`, `bitand`, `bitor`, `bitnot`, `shl`, `shr`; `mod`, `powmod`, `invmod` |
| Coding theory | `hamming_encode`, `hamming_decode`, `hamming_distance`, `parity` |
| Cryptography, cryptanalysis | `rsa_keygen`, `rsa_encrypt`, `rsa_decrypt`, `diffie_hellman`, `pollard_rho`, `fermat_factor` — textbook versions for learning, **not secure** |
| Complexity, algorithms, automata, computability | `compare_growth`, `master_theorem`, `dfa`, `ackermann` |
| Network theory | see graph theory in 2 |
| Formal methods | `satisfiable`, `entails`, `is_tautology` (propositional SAT only) |
| Symbolic computation | the whole tool |
| Type theory | **Not covered** |
| **8. Mathematics for AI** | |
| Linear algebra, tensor algebra | `det`, `inv`, `transpose`, `rank`, `rref`, `trace`, `eigenvals`, `eigenvects`, `diagonalize`, `lu`, `qr`, `singular_values`, `nullspace`, `columnspace`, `solve_linear`, `gram_schmidt`, `expm`, `dot`, `cross`, `norm`, `proj`, `kron`, `outer`, `hadamard`, `shape`, `reshape`, `flatten` |
| Differential and multivariable calculus | see 3 |
| Probability theory | see 5 |
| Statistical and mathematical learning theory | `hoeffding`, `pac_samples`, `vc_bound` |
| Convex and stochastic optimization | `is_convex`, `minimize`, `gradient_descent`, `sgd_linreg` |
| Information theory | see 6 |
| Model building blocks | `sigmoid`, `relu`, `softmax`, `logit`, `mse`, `mae`, `log_loss` |

## Behavior and safety

- Input is never passed to `eval()`, `exec()` or SymPy's string parser
  (`sympify`, which uses `eval`). It is tokenized, rewritten to Python
  expression syntax, parsed with `ast.parse` and evaluated node by node against
  allowlists of syntax, names and functions. Attribute access (`.`), names
  starting with `_`, keyword arguments, `lambda`, comprehensions and imports are
  rejected; quoted text is passed only to the two functions that take text.
- Resource limits: input at most 10,000 characters and 100 levels of brackets;
  exact powers at most about 602,060 digits (2,000,000 bits; use `approx()` for
  larger ones); `factorial` up to 100,000; matrices up to 200 × 200; lists up to
  100,000 elements; integer arguments of number-theory functions limited in
  size per function.
- Each statement has a time limit (`-t`, default 30 s). It interrupts Python
  code; a single long operation inside a C extension (for example big-integer
  arithmetic) finishes first, which is why the size limits exist.
- `random`, `randint` and the Monte Carlo functions use Python's `random`
  module (Mersenne Twister): reproducible with `seed(n)`, **not suitable for
  keys or secrets**. The cryptography functions are for learning only.
- Results are only as exact as SymPy: exact results follow SymPy's algorithms;
  `≈` values and numeric methods (`nsolve`, `nintegrate`, `newton`, statistics
  tests) are approximations to the shown number of digits. `solve` and
  equations report what SymPy finds; for some transcendental equations that is
  not every solution, or no closed form.

### Limitations

- Not tested on Windows (launcher, quoting and console output are unverified).
- The form of symbolic results can differ between SymPy versions (for example
  `1/tan(t)` versus `cot(t)`); values do not.
- An operator chain with more than a few hundred terms (`1+1+...+1`) exceeds
  Python's recursion limit and is rejected; use `sum([...])` instead.

## Exit codes

| Code | Meaning |
| --- | --- |
| `0` | Success |
| `1` | Error in an expression (also if any line from standard input failed), SymPy missing |
| `2` | Invalid command-line arguments |
| `130` | Interrupted with Ctrl+C |

## Tests

```bash
cd python/calc
python3 -m unittest -v test_calc
```

Needs SymPy and no network access; takes about 15 seconds. The tests run every
example from `calc --list` and compare the output, try inputs that must be
rejected (code execution, attribute access, file access), check the size and
time limits, and run the command as a subprocess.

## Versioning

The version is `__version__` in `calc.py`, shown by `calc --version`.
Format `MAJOR.MEDIUM.MINOR`; see [CHANGELOG.md](CHANGELOG.md).
