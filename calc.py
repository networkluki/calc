#!/usr/bin/env python3
"""calc - command-line calculator and computer algebra tool (Linux and Windows).

    calc 5 + 5          ->  5 + 5 = 10
    calc 5+5            ->  5+5=10
    calc 'x^2 = 2'      ->  x^2 = 2  =>  x = -sqrt(2) ... or x = sqrt(2) ...

Exact arithmetic, equations, inequalities and several hundred functions
built on SymPy. Run `calc --list` for the function reference.

Input is never handed to eval(), exec() or SymPy's string parser. It is
tokenized, rewritten into Python expression syntax, parsed with ast.parse
and evaluated node by node against an allowlist of node types, names and
functions, so an expression cannot run Python code.
"""

from __future__ import annotations

import _thread
import argparse
import ast
import difflib
import inspect
import keyword
import math
import os
import random
import re
import shutil
import sys
import threading
import warnings
from functools import reduce

__version__ = '1.0.0'

try:
    import mpmath
    import sympy as sp
    from mpmath import libmp
    from sympy.core.relational import Relational
    from sympy.logic.boolalg import Boolean
    from sympy.printing.str import StrPrinter
except ImportError:  # reported by main(); --help and --version still work
    Relational = Boolean = None
    sp = None
    mpmath = None
    libmp = None
    StrPrinter = object

MIN_SYMPY = (1, 11)

# Resource limits. Exact integers can grow without bound and some operations
# run in C code that a timeout cannot interrupt, so their size is checked first.
MAX_INPUT_CHARS = 10_000
MAX_STRING_CHARS = 1_000
MAX_ITEMS = 100_000
MAX_MATRIX_DIM = 200
MAX_POW_BITS = 2_000_000
MAX_FACTORIAL = 100_000
MAX_PRINT_DIGITS = 20_000
MAX_PRECISION = 1_000
MAX_ITERATIONS = 100_000
MAX_BRACKET_DEPTH = 100
DEFAULT_PRECISION = 15
DEFAULT_TIMEOUT = 30.0


class CalcError(Exception):
    """Invalid input or a failed calculation; the message is shown to the user."""


# ---------------------------------------------------------------------------
# Function registry
# ---------------------------------------------------------------------------

AREAS = {
    'arith': 'Arithmetic',
    'fractions': 'Fractions, decimals and mixed numbers',
    'percent': 'Percentages, changes and interest',
    'powers': 'Powers, roots and exponentials',
    'algebra': 'Algebra: expressions, equations, inequalities, formulas',
    'geometry': 'Geometry: shapes, angles, area and volume',
    'trig': 'Trigonometry',
    'functions': 'Functions, coordinates and graphs',
    'log': 'Logarithms',
    'combinatorics': 'Combinatorics',
    'stats': 'Descriptive statistics',
    'numbertheory': 'Number theory',
    'groups': 'Abstract algebra: groups, rings, fields, Galois theory',
    'sets': 'Set theory',
    'logic': 'Mathematical logic and Boolean algebra',
    'topology': 'Topology',
    'graphs': 'Graph theory and network theory',
    'order': 'Order theory and relations',
    'calculus': 'Calculus: derivatives, integrals, limits, series',
    'complex': 'Complex analysis',
    'fourier': 'Fourier and harmonic analysis, transforms, function spaces',
    'vector': 'Vector and multivariable calculus',
    'ode': 'Differential equations and calculus of variations',
    'dynamics': 'Dynamical systems and chaos',
    'analytic_geometry': 'Analytic and computational geometry',
    'advanced_geometry': 'Differential, algebraic, projective, spherical, hyperbolic, '
                         'Riemannian, fractal, symplectic and convex geometry',
    'probability': 'Probability, random variables and distributions',
    'inference': 'Inferential and Bayesian statistics, hypothesis tests',
    'regression': 'Regression, time series and multivariate statistics',
    'stochastic': 'Stochastic processes, Markov chains and Monte Carlo methods',
    'numerical': 'Numerical analysis',
    'optimization': 'Optimization and linear programming',
    'decision': 'Game theory, decision theory, operations research and queueing',
    'control': 'Control theory',
    'information': 'Information theory and coding theory',
    'finance': 'Financial and actuarial mathematics',
    'models': 'Mathematical modelling, biology and economics',
    'binary': 'Binary and modular arithmetic',
    'crypto': 'Cryptography and cryptanalysis (educational, not secure)',
    'cs': 'Algorithms, complexity, automata and computability',
    'linalg': 'Linear algebra and tensors',
    'ml': 'Mathematics for machine learning',
}


class FuncInfo:
    __slots__ = ('name', 'func', 'area', 'signature', 'doc', 'example', 'expected',
                 'strings', 'exact', 'primary')

    def __init__(self, name, func, area, signature, doc, example, expected, strings,
                 exact, primary):
        self.name = name
        self.func = func
        self.area = area
        self.signature = signature
        self.doc = doc
        self.example = example
        self.expected = expected
        self.strings = strings
        self.exact = exact
        self.primary = primary


FUNCTIONS: dict[str, FuncInfo] = {}


def register(name, area, signature, doc, example=None, expected=None, aliases=(),
             strings=False, exact=False):
    """Register a calc function.

    example/expected document the function and are run by the test suite:
    `calc -q <example>` must print exactly `expected`.
    strings=True lets the function receive string literals; every other
    function rejects them. exact=True shows the result as an exact value
    even when the input contains decimals.
    """
    if area not in AREAS:
        raise ValueError(f'unknown area {area!r}')

    def decorator(func):
        for i, n in enumerate((name,) + tuple(aliases)):
            if n in FUNCTIONS:
                raise ValueError(f'duplicate function name {n!r}')
            FUNCTIONS[n] = FuncInfo(n, func, area, signature, doc, example, expected,
                                    strings, exact, i == 0)
        return func
    return decorator


def sympy_function(name, target, area, signature, doc, example=None, expected=None,
                   aliases=()):
    """Register a SymPy function by attribute name, resolved at call time."""
    def call(*args):
        return getattr(sp, target)(*args)
    call.__name__ = target
    call.__wrapped_sympy__ = True
    register(name, area, signature, doc, example, expected, aliases)(call)


# ---------------------------------------------------------------------------
# Display types
# ---------------------------------------------------------------------------

class Text(str):
    """Preformatted text, printed as is (tables, plots)."""


class Labeled:
    """Named results such as `mean = 3, sd = 1`."""

    def __init__(self, items):
        self.items = list(items)

    def __getitem__(self, key):
        for label, value in self.items:
            if label == key:
                return value
        raise CalcError(f'no result named {key}')


class Percent:
    """A fraction shown as a percentage."""

    def __init__(self, value):
        self.value = value


# ---------------------------------------------------------------------------
# Value conversion helpers used by the library
# ---------------------------------------------------------------------------

def _unwrap(v):
    if isinstance(v, Percent):
        return v.value
    if isinstance(v, (Labeled, Text)):
        raise CalcError('this result cannot be used in a calculation')
    return v


def normalize(v, depth=0):
    """Convert Python results of library functions into SymPy objects."""
    if depth > 50:
        raise CalcError('result is nested too deeply')
    if isinstance(v, bool):
        return sp.true if v else sp.false
    if isinstance(v, int):
        return sp.Integer(v)
    if isinstance(v, float):
        return sp.Float(v)
    if isinstance(v, complex):
        return sp.Float(v.real) + sp.Float(v.imag) * sp.I
    if mpmath is not None and isinstance(v, mpmath.mpf):
        return sp.Float(v)
    if mpmath is not None and isinstance(v, mpmath.mpc):
        return sp.Float(v.real) + sp.Float(v.imag) * sp.I
    if isinstance(v, (list, tuple)):
        return type(v)(normalize(x, depth + 1) for x in v)
    if isinstance(v, dict):
        return {normalize(k, depth + 1): normalize(x, depth + 1) for k, x in v.items()}
    if isinstance(v, (set, frozenset)):
        return sp.FiniteSet(*(normalize(x, depth + 1) for x in v))
    if sp is not None and isinstance(v, sp.MatrixBase) and not isinstance(v, sp.ImmutableMatrix):
        return sp.ImmutableMatrix(v)
    return v


def _expr(v, what='argument'):
    """An expression; an equation a = b counts as a - b."""
    v = _unwrap(v)
    if isinstance(v, sp.Equality):
        return v.lhs - v.rhs
    if isinstance(v, sp.Expr):
        return v
    if isinstance(v, int) and not isinstance(v, bool):
        return sp.Integer(v)
    if isinstance(v, float):
        return sp.Float(v)
    raise CalcError(f'{what} must be a number or an expression')


def _number(v, what='argument'):
    v = _expr(v, what)
    if not v.is_number:
        raise CalcError(f'{what} must be a number, not {sstr(v)}')
    return v


def _real(v, what='argument'):
    v = _number(v, what)
    if v.is_extended_real is False:
        raise CalcError(f'{what} must be a real number')
    if v.is_finite is False:
        raise CalcError(f'{what} must be finite')
    return v


def _int(v, what='argument', lo=None, hi=None):
    v = _unwrap(v)
    if isinstance(v, int) and not isinstance(v, bool):
        v = sp.Integer(v)
    if not (isinstance(v, sp.Basic) and v.is_Integer):
        if isinstance(v, sp.Float) and v == int(v):
            v = sp.Integer(int(v))
        else:
            raise CalcError(f'{what} must be an integer')
    n = int(v)
    if lo is not None and n < lo:
        raise CalcError(f'{what} must be at least {lo}')
    if hi is not None and n > hi:
        raise CalcError(f'{what} must be at most {hi}')
    return n


def _symbol(v, what='variable'):
    v = _unwrap(v)
    if isinstance(v, sp.Symbol):
        return v
    names = {sp.I: 'i', sp.E: 'e', sp.pi: 'pi'}
    if isinstance(v, sp.Basic) and v in names:
        raise CalcError(f'{names[v]} is a constant; use another variable name such as k')
    raise CalcError(f'{what} must be a variable name such as x')


def _symbols(v, what='variables'):
    v = _unwrap(v)
    if isinstance(v, sp.Symbol):
        return [v]
    return [_symbol(s, what) for s in _seq(v, what)]


def _seq(v, what='list', limit=MAX_ITEMS):
    v = _unwrap(v)
    if isinstance(v, (list, tuple)):
        items = list(v)
    elif isinstance(v, sp.MatrixBase):
        if v.rows != 1 and v.cols != 1:
            raise CalcError(f'{what} must be a list, not a matrix')
        items = list(v)
    elif isinstance(v, sp.FiniteSet):
        items = sorted(v, key=sp.default_sort_key)
    else:
        raise CalcError(f'{what} must be a list such as [1, 2, 3]')
    if len(items) > limit:
        raise CalcError(f'{what} has more than {limit} elements')
    return items


def _numbers(v, what='data', minimum=1):
    items = [_number(x, what) for x in _seq(v, what)]
    if len(items) < minimum:
        raise CalcError(f'{what} needs at least {minimum} value{"s" if minimum != 1 else ""}')
    return items


def _reals(v, what='data', minimum=1):
    items = [_real(x, what) for x in _seq(v, what)]
    if len(items) < minimum:
        raise CalcError(f'{what} needs at least {minimum} value{"s" if minimum != 1 else ""}')
    return items


def _args_or_list(args, what='values'):
    """f(1, 2, 3) or f([1, 2, 3])."""
    if len(args) == 1 and isinstance(_unwrap(args[0]), (list, tuple, sp.MatrixBase, sp.FiniteSet)):
        return _seq(args[0], what)
    return [_unwrap(a) for a in args]


def _matrix(v, what='matrix'):
    v = _unwrap(v)
    if isinstance(v, sp.MatrixBase):
        m = v
    elif isinstance(v, (list, tuple)):
        if not v:
            raise CalcError(f'{what} is empty')
        if all(isinstance(r, (list, tuple)) for r in v):
            widths = {len(r) for r in v}
            if len(widths) != 1 or 0 in widths:
                raise CalcError(f'{what}: all rows must have the same length')
            rows = [[_unwrap(x) for x in r] for r in v]
        elif any(isinstance(r, (list, tuple)) for r in v):
            raise CalcError(f'{what}: mix of rows and numbers')
        else:
            rows = [[_unwrap(x)] for x in v]
        if len(rows) > MAX_MATRIX_DIM or len(rows[0]) > MAX_MATRIX_DIM:
            raise CalcError(f'{what} is larger than {MAX_MATRIX_DIM}x{MAX_MATRIX_DIM}')
        for r in rows:
            for x in r:
                if not isinstance(x, sp.Expr):
                    raise CalcError(f'{what} elements must be numbers or expressions')
        m = sp.ImmutableMatrix(rows)
    else:
        raise CalcError(f'{what} must be a matrix such as [[1, 2], [3, 4]]')
    if m.rows > MAX_MATRIX_DIM or m.cols > MAX_MATRIX_DIM:
        raise CalcError(f'{what} is larger than {MAX_MATRIX_DIM}x{MAX_MATRIX_DIM}')
    return sp.ImmutableMatrix(m)


def _square(v, what='matrix'):
    m = _matrix(v, what)
    if m.rows != m.cols:
        raise CalcError(f'{what} must be square')
    return m


def _vector(v, what='vector'):
    m = _matrix(v, what)
    if m.cols != 1 and m.rows != 1:
        raise CalcError(f'{what} must be a vector such as [1, 2, 3]')
    return sp.ImmutableMatrix(list(m))


def _point(v, what='point'):
    items = [_expr(x, what) for x in _seq(v, what)]
    if len(items) < 2:
        raise CalcError(f'{what} needs at least two coordinates')
    return items


def _prob(v, what='probability'):
    p = _real(v, what)
    if (p < 0) == sp.true or (p > 1) == sp.true:
        raise CalcError(f'{what} must be between 0 and 1')
    return p


def _positive(v, what='argument'):
    x = _real(v, what)
    if (x <= 0) == sp.true:
        raise CalcError(f'{what} must be positive')
    return x


def _nonneg(v, what='argument'):
    x = _real(v, what)
    if (x < 0) == sp.true:
        raise CalcError(f'{what} must not be negative')
    return x


def _set(v, what='set'):
    v = _unwrap(v)
    if isinstance(v, sp.Set):
        return v
    if isinstance(v, (list, tuple)):
        return sp.FiniteSet(*v)
    raise CalcError(f'{what} must be a set such as {{1, 2, 3}} or interval(0, 1)')


def _free_var(expr, what='expression'):
    """The only variable of expr."""
    syms = sorted(expr.free_symbols, key=lambda s: s.name)
    if len(syms) != 1:
        raise CalcError(f'name the variable: {what} has '
                        f'{"no variables" if not syms else "several variables"}')
    return syms[0]


def _float(v, digits=None):
    """A real value (exact or not) as a Float with the given number of digits."""
    digits = digits or STATE.precision
    if isinstance(v, (sp.Float, sp.Rational, int, float)):
        return sp.Float(v, digits)
    r = sp.N(v, digits + 5)
    if not isinstance(r, sp.Float):
        raise CalcError(f'expected a real number, got {sstr(v)}')
    return sp.Float(r, digits)


def _mpf(v):
    """A real SymPy value as an mpmath number with guard digits."""
    return mpmath.mpf(_float(v, STATE.precision + 10)._mpf_)


def _mp(v, what='argument'):
    """A real argument as an mpmath number."""
    return _mpf(_real(v, what))


def _bool(v):
    v = _unwrap(v)
    if v in (True, sp.true):
        return True
    if v in (False, sp.false):
        return False
    raise CalcError('expected true or false')


def _check_pow_size(base, exp):
    """Refuse exact powers whose result would be enormous (computed in C, so a
    timeout could not stop it)."""
    if not (isinstance(base, sp.Basic) and isinstance(exp, sp.Basic)):
        return
    if not (base.is_Rational and exp.is_Rational) or base in (0, 1, -1):
        return
    e = abs(exp)
    whole = e.p // e.q
    bits = max(abs(base.p).bit_length(), abs(base.q).bit_length())
    if whole * bits > MAX_POW_BITS:
        digits = whole * bits * 30103 // 100000
        size = f'about {digits:,}' if digits < 10 ** 30 else 'more than 10^30'
        raise CalcError(f'exact result would have {size} digits '
                        f'(limit {MAX_POW_BITS * 30103 // 100000:,}); '
                        f'use approx(), for example approx(2)^1e9')


class _State:
    """Settings visible to library functions."""
    precision = DEFAULT_PRECISION
    numeric = False
    rng = random.Random()
    rv_counter = 0


STATE = _State()


# ===========================================================================
# Function library
# ===========================================================================

# --- 1. Basic mathematics: arithmetic ----------------------------------------

@register('abs', 'arith', 'abs(x)', 'absolute value (modulus for complex numbers)',
          'abs(-7.5)', '7.5')
def f_abs(x):
    return sp.Abs(_expr(x, 'x'))


sympy_function('sign', 'sign', 'arith', 'sign(x)', 'sign: -1, 0 or 1', 'sign(-3)', '-1')
sympy_function('floor', 'floor', 'arith', 'floor(x)', 'round down to an integer',
               'floor(-2.5)', '-3')
sympy_function('ceil', 'ceiling', 'arith', 'ceil(x)', 'round up to an integer',
               'ceil(2.1)', '3', aliases=('ceiling',))


@register('trunc', 'arith', 'trunc(x)', 'remove the decimals (round toward zero)',
          'trunc(-2.7)', '-2')
def f_trunc(x):
    x = _real(x, 'x')
    return sp.floor(x) if (x >= 0) == sp.true else sp.ceiling(x)


@register('round', 'arith', 'round(x, n=0)',
          'round to n decimals, halves away from zero (2.5 -> 3)', 'round(2.345, 2)', '2.35')
def f_round(x, n=0):
    x = _real(x, 'x')
    n = _int(n, 'decimals', -1000, 1000)
    scale = sp.Integer(10) ** n
    y = x * scale
    r = sp.sign(y) * sp.floor(sp.Abs(y) + sp.Rational(1, 2))
    if not r.is_Integer:
        raise CalcError('round: cannot determine the value exactly')
    result = r / scale
    if n <= 0:
        return result
    return sp.Float(result, max(1, len(str(abs(int(r))))))


@register('mod', 'arith', 'mod(a, b)', 'remainder of a/b with the sign of b (also a % b)',
          'mod(17, 5)', '2')
def f_mod(a, b):
    a, b = _expr(a, 'a'), _expr(b, 'b')
    if b.is_zero:
        raise CalcError('division by zero')
    return sp.Mod(a, b)


@register('divmod', 'arith', 'divmod(a, b)', 'quotient and remainder (integer division)',
          'divmod(17, 5)', '(3, 2)')
def f_divmod(a, b):
    a, b = _real(a, 'a'), _real(b, 'b')
    if b.is_zero:
        raise CalcError('division by zero')
    return (sp.floor(a / b), sp.Mod(a, b))


@register('max', 'arith', 'max(a, b, ...) / max(list)', 'largest value', 'max(3, 9, 4)', '9')
def f_max(*args):
    items = _args_or_list(args)
    if not items:
        raise CalcError('max needs at least one value')
    return sp.Max(*[_expr(a) for a in items])


@register('min', 'arith', 'min(a, b, ...) / min(list)', 'smallest value', 'min([3, 9, 4])', '3')
def f_min(*args):
    items = _args_or_list(args)
    if not items:
        raise CalcError('min needs at least one value')
    return sp.Min(*[_expr(a) for a in items])


@register('sum', 'arith', 'sum(a, b, ...) / sum(list) / sum(f, n, a, b)',
          'add values, or sum f for n = a..b (b may be oo)', 'sum(1/n^2, n, 1, oo)',
          'pi^2/6 ≈ 1.64493406684823')
def f_sum(*args):
    _reject_constant_index(args)
    if len(args) == 4 and isinstance(_unwrap(args[1]), sp.Symbol):
        f, n, a, b = args
        return sp.summation(_expr(f, 'f'), (_symbol(n), _expr(a, 'a'), _expr(b, 'b')))
    items = _args_or_list(args)
    return sp.Add(*[_expr(a) for a in items])


def _reject_constant_index(args):
    """sum(i^2, i, 1, 10): i is the imaginary unit, not an index; say so instead of adding.
    (To add four values where the second is i, use the list form sum([a, i, c, d]).)"""
    if len(args) == 4 and _unwrap(args[1]) == sp.I:
        _symbol(args[1], 'index')


@register('prod', 'arith', 'prod(a, b, ...) / prod(list) / prod(f, n, a, b)',
          'multiply values, or the product of f for n = a..b', 'prod(n, n, 1, 5)', '120',
          aliases=('product',))
def f_prod(*args):
    _reject_constant_index(args)
    if len(args) == 4 and isinstance(_unwrap(args[1]), sp.Symbol):
        f, n, a, b = args
        return sp.product(_expr(f, 'f'), (_symbol(n), _expr(a, 'a'), _expr(b, 'b')))
    items = _args_or_list(args)
    return sp.Mul(*[_expr(a) for a in items])


@register('len', 'arith', 'len(x)', 'number of elements of a list, set, matrix or string',
          'len([4, 5, 6])', '3', strings=True)
def f_len(x):
    x = _unwrap(x)
    if isinstance(x, sp.FiniteSet):
        return len(x)
    if isinstance(x, (list, tuple, str, dict)):
        return len(x)
    if isinstance(x, sp.MatrixBase):
        return len(x)
    raise CalcError('len needs a list, finite set, matrix or string')


# --- fractions and decimals ----------------------------------------------------

@register('fraction', 'fractions', 'fraction(x)', 'exact fraction of a decimal number',
          'fraction(0.375)', '3/8 = 0.375', exact=True)
def f_fraction(x):
    x = _number(x, 'x')
    if isinstance(x, sp.Float):
        return sp.nsimplify(x, rational=True)
    return x


@register('mixed', 'fractions', 'mixed(x)', 'fraction as a mixed number', 'mixed(7/3)', '2 1/3')
def f_mixed(x):
    x = sp.nsimplify(_real(x, 'x'), rational=True)
    if not x.is_Rational:
        raise CalcError('mixed needs a fraction')
    sign = '-' if x < 0 else ''
    x = abs(x)
    whole, rest = divmod(x.p, x.q)
    if rest == 0:
        return Text(f'{sign}{whole}')
    if whole == 0:
        return Text(f'{sign}{rest}/{x.q}')
    return Text(f'{sign}{whole} {rest}/{x.q}')


@register('numer', 'fractions', 'numer(x)', 'numerator of a fraction', 'numer(6/8)', '3',
          aliases=('numerator',))
def f_numer(x):
    return sp.fraction(sp.together(_expr(x, 'x')))[0]


@register('denom', 'fractions', 'denom(x)', 'denominator of a fraction', 'denom(6/8)', '4',
          aliases=('denominator',))
def f_denom(x):
    return sp.fraction(sp.together(_expr(x, 'x')))[1]


@register('approx', 'fractions', 'approx(x, digits=15)', 'decimal approximation',
          'approx(pi, 30)', '3.14159265358979323846264338328', aliases=('decimal',))
def f_approx(x, digits=None):
    d = STATE.precision if digits is None else _int(digits, 'digits', 1, MAX_PRECISION)
    x = _unwrap(x)
    if isinstance(x, (list, tuple, sp.MatrixBase)):
        return approx(normalize(x), d)
    return sp.N(_expr(x, 'x'), d)


@register('recurring', 'fractions', 'recurring(x)',
          'decimal expansion with the repeating part in parentheses', 'recurring(1/7)',
          '0.(142857)', exact=True)
def f_recurring(x):
    x = sp.nsimplify(_real(x, 'x'), rational=True)
    if not x.is_Rational:
        raise CalcError('recurring needs a fraction')
    sign = '-' if x < 0 else ''
    p, q = abs(x.p), x.q
    whole, rem = divmod(p, q)
    digits, seen = [], {}
    while rem and rem not in seen:
        if len(digits) > 100_000:
            raise CalcError('repeating part is longer than 100000 digits')
        seen[rem] = len(digits)
        rem *= 10
        digits.append(str(rem // q))
        rem %= q
    if not digits:
        return Text(f'{sign}{whole}')
    if not rem:
        return Text(f'{sign}{whole}.{"".join(digits)}')
    start = seen[rem]
    return Text(f'{sign}{whole}.{"".join(digits[:start])}({"".join(digits[start:])})')


# --- percentages and interest ----------------------------------------------------

@register('percent', 'percent', 'percent(part, whole)', 'how many percent part is of whole',
          'percent(30, 120)', '25%')
def f_percent(part, whole):
    whole = _expr(whole, 'whole')
    if whole.is_zero:
        raise CalcError('division by zero')
    return Percent(_expr(part, 'part') / whole)


@register('change', 'percent', 'change(old, new)', 'percentage change from old to new',
          'change(80, 100)', '25%')
def f_change(old, new):
    old = _expr(old, 'old')
    if old.is_zero:
        raise CalcError('change from 0 is undefined')
    return Percent((_expr(new, 'new') - old) / old)


@register('simple_interest', 'percent', 'simple_interest(P, r, t)',
          'interest P*r*t; rate as fraction or with %, e.g. 3%', 'simple_interest(1000, 3%, 2)',
          '60')
def f_simple_interest(P, r, t):
    return _expr(P, 'P') * _expr(r, 'r') * _expr(t, 't')


@register('compound', 'percent', 'compound(P, r, n, k=1)',
          'value after n periods at rate r, compounded k times per period',
          'compound(1000, 5%, 2)', '2205/2 = 1102.5')
def f_compound(P, r, n, k=1):
    k = _expr(k, 'k')
    return _expr(P, 'P') * (1 + _expr(r, 'r') / k) ** (_expr(n, 'n') * k)


@register('cont_compound', 'percent', 'cont_compound(P, r, t)',
          'continuous compounding P*e^(r*t)', 'cont_compound(100, 5%, 10)',
          '100*exp(1/2) ≈ 164.872127070013')
def f_cont_compound(P, r, t):
    return _expr(P, 'P') * sp.exp(_expr(r, 'r') * _expr(t, 't'))


# --- powers and roots --------------------------------------------------------------

@register('sqrt', 'powers', 'sqrt(x)', 'square root (also √x)', 'sqrt(72)',
          '6*sqrt(2) ≈ 8.48528137423857')
def f_sqrt(x):
    return sp.sqrt(_expr(x, 'x'))


@register('cbrt', 'powers', 'cbrt(x)', 'real cube root', 'cbrt(-27)', '-3')
def f_cbrt(x):
    return sp.real_root(_expr(x, 'x'), 3)


@register('root', 'powers', 'root(x, n)', 'n-th root (real root for odd n)', 'root(32, 5)', '2')
def f_root(x, n):
    x, n = _expr(x, 'x'), _expr(n, 'n')
    if n.is_zero:
        raise CalcError('root: n must not be 0')
    if n.is_Integer and int(n) % 2 == 1:
        return sp.real_root(x, n)
    return sp.root(x, n)


sympy_function('exp', 'exp', 'powers', 'exp(x)', 'e to the power x', 'exp(log(5))', '5')


@register('pow', 'powers', 'pow(a, b) / pow(a, b, m)', 'power a^b, or a^b mod m',
          'pow(3, 200, 7)', '2')
def f_pow(a, b, m=None):
    if m is not None:
        return f_powmod(a, b, m)
    a, b = _expr(a, 'a'), _expr(b, 'b')
    _check_pow_size(a, b)
    return a ** b


# --- algebra -------------------------------------------------------------------------

sympy_function('simplify', 'simplify', 'algebra', 'simplify(expr)', 'simplify an expression',
               'simplify((x^2 - 1)/(x - 1))', 'x + 1')
sympy_function('expand', 'expand', 'algebra', 'expand(expr)', 'multiply out brackets',
               'expand((x + 2)^2)', 'x^2 + 4*x + 4')
sympy_function('cancel', 'cancel', 'algebra', 'cancel(expr)', 'cancel common factors',
               'cancel((x^2 + 2x + 1)/(x + 1))', 'x + 1')
sympy_function('together', 'together', 'algebra', 'together(expr)',
               'combine into one fraction', 'together(1/x + 1/y)', '(x + y)/(x*y)')


@register('factor', 'algebra', 'factor(expr)',
          'factor a polynomial, or an integer into primes', 'factor(x^2 - 5x + 6)',
          '(x - 3)*(x - 2)')
def f_factor(x):
    x = _expr(x, 'expression')
    if x.is_Integer:
        n = int(x)
        if n in (0, 1, -1):
            return x
        if abs(n).bit_length() > 512:
            raise CalcError('factor: integer is too large (limit 512 bits)')
        factors = sp.factorint(abs(n))
        terms = [sp.Pow(p, e, evaluate=False) if e > 1 else sp.Integer(p)
                 for p, e in sorted(factors.items())]
        if n < 0:
            terms.insert(0, sp.Integer(-1))
        if len(terms) == 1:
            return terms[0]
        return sp.Mul(*terms, evaluate=False)
    return sp.factor(x)


@register('collect', 'algebra', 'collect(expr, x)', 'collect terms by powers of x',
          'collect(a x + b x + c, x)', 'c + x*(a + b)')
def f_collect(expr, x):
    return sp.collect(sp.expand(_expr(expr, 'expression')), _symbol(x))


@register('apart', 'algebra', 'apart(expr, x)', 'partial fractions', 'apart(1/(x^2 - 1), x)',
          '-1/(2*(x + 1)) + 1/(2*(x - 1))')
def f_apart(expr, x=None):
    expr = _expr(expr, 'expression')
    return sp.apart(expr, _symbol(x) if x is not None else _free_var(expr))


@register('subs', 'algebra', 'subs(expr, x, value) / subs(expr, {x: 1, y: 2})',
          'substitute values for variables', 'subs(x^2 + y, {x: 3, y: 1})', '10')
def f_subs(expr, old, new=None):
    expr = _unwrap(expr)
    if not isinstance(expr, (sp.Basic, sp.MatrixBase)):
        raise CalcError('subs needs an expression')
    old = _unwrap(old)
    if isinstance(old, dict):
        if new is not None:
            raise CalcError('usage: subs(expr, {x: value})')
        mapping = {_expr(k, 'variable'): _expr(v, 'value') for k, v in old.items()}
    else:
        if new is None:
            raise CalcError('usage: subs(expr, x, value)')
        mapping = {_expr(old, 'variable'): _expr(new, 'value')}
    return expr.subs(mapping, simultaneous=True)


@register('at', 'algebra', 'at(expr, x, value)', 'value of expr at x = value (keeps derivatives '
          'such as y\'(0) unevaluated)', 'at(x^2 + 1, x, 3)', '10')
def f_at(expr, x, value):
    expr = _expr(expr, 'expression')
    x, value = _symbol(x), _expr(value, 'value')
    if value == x:
        return expr
    if expr.atoms(sp.Derivative):
        return sp.Subs(expr, x, value)
    return expr.subs(x, value)


@register('solve', 'algebra', 'solve(eq, x) / solve([eq1, eq2], [x, y])',
          'solve equations (write a == b or a - b) and inequalities',
          'solve(x^2 == 2x + 3, x)', '[-1, 3]')
def f_solve(eq, var=None):
    eq = _unwrap(eq)
    if isinstance(eq, (list, tuple)):
        exprs = [_expr(e, 'equation') for e in eq]
        variables = _symbols(var) if var is not None else None
        return sp.solve(exprs, variables, dict=True) if variables else sp.solve(exprs, dict=True)
    if isinstance(eq, (Relational, sp.And, sp.Or)) and not isinstance(eq, sp.Equality):
        v = _symbol(var) if var is not None else _free_var(eq)
        return sp.solveset(eq, v, sp.S.Reals)
    e = _expr(eq, 'equation')
    v = _symbol(var) if var is not None else _free_var(e)
    return sp.solve(e, v)


@register('roots', 'algebra', 'roots(p, x)', 'roots of a polynomial with multiplicities',
          'roots(x^3 - 3x + 2, x)', '{-2: 1, 1: 2}')
def f_roots(p, x=None):
    p = _expr(p, 'polynomial')
    x = _symbol(x) if x is not None else _free_var(p)
    return dict(sorted(sp.roots(sp.Poly(p, x)).items(), key=lambda kv: sp.default_sort_key(kv[0])))


@register('degree', 'algebra', 'degree(p, x)', 'degree of a polynomial',
          'degree(4x^3 - x + 1, x)', '3')
def f_degree(p, x=None):
    p = _expr(p, 'polynomial')
    return sp.degree(p, _symbol(x) if x is not None else _free_var(p))


@register('coeffs', 'algebra', 'coeffs(p, x)', 'coefficients, highest power first',
          'coeffs(2x^2 - 3, x)', '[2, 0, -3]')
def f_coeffs(p, x=None):
    p = _expr(p, 'polynomial')
    return sp.Poly(p, _symbol(x) if x is not None else _free_var(p)).all_coeffs()


@register('polydiv', 'algebra', 'polydiv(p, q, x)', 'polynomial division: (quotient, remainder)',
          'polydiv(x^3 + 1, x + 2, x)', '(x^2 - 2*x + 4, -7)')
def f_polydiv(p, q, x=None):
    p, q = _expr(p, 'p'), _expr(q, 'q')
    if q.is_zero:
        raise CalcError('division by zero')
    x = _symbol(x) if x is not None else _free_var(p + q)
    return sp.div(p, q, x)


@register('discriminant', 'algebra', 'discriminant(p, x)', 'discriminant of a polynomial',
          'discriminant(x^2 + 4x + 1, x)', '12')
def f_discriminant(p, x=None):
    p = _expr(p, 'polynomial')
    return sp.discriminant(p, _symbol(x) if x is not None else _free_var(p))


@register('complete_square', 'algebra', 'complete_square(p, x)',
          'write a quadratic as a*(x + h)^2 + k', 'complete_square(x^2 + 6x + 5, x)',
          '(x + 3)^2 - 4')
def f_complete_square(p, x=None):
    p = _expr(p, 'polynomial')
    x = _symbol(x) if x is not None else _free_var(p)
    poly = sp.Poly(p, x)
    if poly.degree() != 2:
        raise CalcError('complete_square needs a polynomial of degree 2')
    a, b, c = poly.all_coeffs()
    return a * (x + b / (2 * a)) ** 2 + (c - b ** 2 / (4 * a))


@register('Eq', 'algebra', 'Eq(a, b)', 'the equation a = b (same as a == b)',
          'solve(Eq(2x, 8), x)', '[4]')
def f_eq(a, b):
    return sp.Eq(_expr(a, 'a'), _expr(b, 'b'))


@register('nsolve', 'numerical', 'nsolve(f, x, start)', 'numeric root of f = 0 near start',
          'nsolve(cos(x) == x, x, 1)', '0.739085133215161')
def f_nsolve(f, x, start):
    f = _unwrap(f)
    if isinstance(f, (list, tuple)):
        exprs = [_expr(e, 'equation') for e in f]
        return sp.nsolve(exprs, _symbols(x), [_number(s) for s in _seq(start, 'start')],
                         prec=STATE.precision)
    return sp.nsolve(_expr(f, 'f'), _symbol(x), _number(start, 'start'), prec=STATE.precision)


# --- geometry (basic) ----------------------------------------------------------------

def _measure_args(*values):
    return [_expr(v) for v in values]


@register('area_circle', 'geometry', 'area_circle(r)', 'area of a circle pi*r^2',
          'area_circle(3)', '9*pi ≈ 28.2743338823081')
def f_area_circle(r):
    return sp.pi * _expr(r, 'r') ** 2


@register('circumference', 'geometry', 'circumference(r)', 'circumference 2*pi*r',
          'circumference(5)', '10*pi ≈ 31.4159265358979')
def f_circumference(r):
    return 2 * sp.pi * _expr(r, 'r')


@register('area_triangle', 'geometry', 'area_triangle(b, h)', 'area of a triangle b*h/2',
          'area_triangle(6, 4)', '12')
def f_area_triangle(b, h):
    return _expr(b, 'b') * _expr(h, 'h') / 2


@register('heron', 'geometry', 'heron(a, b, c)', 'triangle area from its three sides',
          'heron(3, 4, 5)', '6')
def f_heron(a, b, c):
    a, b, c = _measure_args(a, b, c)
    s = (a + b + c) / 2
    sq = s * (s - a) * (s - b) * (s - c)
    if sq.is_number and (sq < 0) == sp.true:
        raise CalcError('these sides do not form a triangle')
    return sp.sqrt(sp.expand(sq))


@register('area_trapezoid', 'geometry', 'area_trapezoid(a, b, h)',
          'area of a trapezoid (a + b)*h/2', 'area_trapezoid(3, 5, 2)', '8')
def f_area_trapezoid(a, b, h):
    a, b, h = _measure_args(a, b, h)
    return (a + b) * h / 2


@register('area_regular_polygon', 'geometry', 'area_regular_polygon(n, s)',
          'area of a regular n-gon with side s', 'area_regular_polygon(6, 2)',
          '6*sqrt(3) ≈ 10.3923048454133')
def f_area_regular_polygon(n, s):
    n = _int(n, 'n', 3, 10**6)
    s = _expr(s, 's')
    return sp.nsimplify(n * s ** 2 / (4 * sp.tan(sp.pi / n)))


@register('angle_sum', 'geometry', 'angle_sum(n)', 'sum of the interior angles of an n-gon '
          'in degrees', 'angle_sum(5)', '540')
def f_angle_sum(n):
    return (_int(n, 'n', 3) - 2) * 180


@register('hypot', 'geometry', 'hypot(a, b)', 'hypotenuse sqrt(a^2 + b^2) (Pythagoras)',
          'hypot(5, 12)', '13', aliases=('pythagoras',))
def f_hypot(a, b):
    a, b = _measure_args(a, b)
    return sp.sqrt(a ** 2 + b ** 2)


@register('leg', 'geometry', 'leg(c, a)', 'the other leg of a right triangle sqrt(c^2 - a^2)',
          'leg(13, 5)', '12')
def f_leg(c, a):
    c, a = _measure_args(c, a)
    return sp.sqrt(c ** 2 - a ** 2)


@register('vol_sphere', 'geometry', 'vol_sphere(r)', 'volume of a sphere 4*pi*r^3/3',
          'vol_sphere(3)', '36*pi ≈ 113.097335529233')
def f_vol_sphere(r):
    return sp.Rational(4, 3) * sp.pi * _expr(r, 'r') ** 3


@register('area_sphere', 'geometry', 'area_sphere(r)', 'surface area of a sphere 4*pi*r^2',
          'area_sphere(1)', '4*pi ≈ 12.5663706143592')
def f_area_sphere(r):
    return 4 * sp.pi * _expr(r, 'r') ** 2


@register('vol_cylinder', 'geometry', 'vol_cylinder(r, h)', 'volume of a cylinder pi*r^2*h',
          'vol_cylinder(2, 5)', '20*pi ≈ 62.8318530717959')
def f_vol_cylinder(r, h):
    return sp.pi * _expr(r, 'r') ** 2 * _expr(h, 'h')


@register('area_cylinder', 'geometry', 'area_cylinder(r, h)',
          'total surface area of a cylinder 2*pi*r*(r + h)', 'area_cylinder(1, 2)',
          '6*pi ≈ 18.8495559215388')
def f_area_cylinder(r, h):
    r, h = _measure_args(r, h)
    return 2 * sp.pi * r * (r + h)


@register('vol_cone', 'geometry', 'vol_cone(r, h)', 'volume of a cone pi*r^2*h/3',
          'vol_cone(3, 4)', '12*pi ≈ 37.6991118430775')
def f_vol_cone(r, h):
    return sp.pi * _expr(r, 'r') ** 2 * _expr(h, 'h') / 3


@register('vol_pyramid', 'geometry', 'vol_pyramid(B, h)', 'volume of a pyramid B*h/3 '
          '(B = base area)', 'vol_pyramid(9, 4)', '12')
def f_vol_pyramid(B, h):
    return _expr(B, 'B') * _expr(h, 'h') / 3


# --- trigonometry ------------------------------------------------------------------------

for _name, _target, _doc, _ex, _exp in [
        ('sin', 'sin', 'sine (radians; use ° for degrees)', 'sin(pi/6)', '1/2 = 0.5'),
        ('cos', 'cos', 'cosine', 'cos(60°)', '1/2 = 0.5'),
        ('tan', 'tan', 'tangent', 'tan(pi/4)', '1'),
        ('cot', 'cot', 'cotangent', 'cot(pi/4)', '1'),
        ('sec', 'sec', 'secant 1/cos', 'sec(0)', '1'),
        ('csc', 'csc', 'cosecant 1/sin', 'csc(pi/2)', '1'),
        ('asin', 'asin', 'inverse sine (radians)', 'asin(1/2)', 'pi/6 ≈ 0.523598775598299'),
        ('acos', 'acos', 'inverse cosine', 'acos(0)', 'pi/2 ≈ 1.5707963267949'),
        ('atan', 'atan', 'inverse tangent', 'atan(1)', 'pi/4 ≈ 0.785398163397448'),
        ('acot', 'acot', 'inverse cotangent', 'acot(1)', 'pi/4 ≈ 0.785398163397448'),
        ('sinh', 'sinh', 'hyperbolic sine', 'sinh(0)', '0'),
        ('cosh', 'cosh', 'hyperbolic cosine', 'cosh(0)', '1'),
        ('tanh', 'tanh', 'hyperbolic tangent', 'tanh(0)', '0'),
        ('asinh', 'asinh', 'inverse hyperbolic sine', 'asinh(0)', '0'),
        ('acosh', 'acosh', 'inverse hyperbolic cosine', 'acosh(1)', '0'),
        ('atanh', 'atanh', 'inverse hyperbolic tangent', 'atanh(0)', '0')]:
    _aliases = (('arc' + _name[1:],)
                if _name.startswith('a') and _name not in ('acosh', 'asinh', 'atanh') else ())
    sympy_function(_name, _target, 'trig', f'{_name}(x)', _doc, _ex, _exp, aliases=_aliases)


@register('atan2', 'trig', 'atan2(y, x)', 'angle of the point (x, y) in radians',
          'atan2(1, -1)', '3*pi/4 ≈ 2.35619449019234')
def f_atan2(y, x):
    return sp.atan2(_real(y, 'y'), _real(x, 'x'))


@register('deg', 'trig', 'deg(x)', 'radians to degrees', 'deg(pi/3)', '60')
def f_deg(x):
    return _expr(x, 'x') * 180 / sp.pi


@register('rad', 'trig', 'rad(x)', 'degrees to radians (or write 30°)', 'rad(45)',
          'pi/4 ≈ 0.785398163397448')
def f_rad(x):
    return _expr(x, 'x') * sp.pi / 180


@register('law_cos', 'trig', 'law_cos(a, b, C)', 'side c opposite angle C (law of cosines)',
          'law_cos(3, 4, 90°)', '5')
def f_law_cos(a, b, C):
    a, b, C = _measure_args(a, b, C)
    return sp.sqrt(sp.expand(a ** 2 + b ** 2 - 2 * a * b * sp.cos(C)))


@register('law_sin', 'trig', 'law_sin(a, A, B)', 'side b opposite angle B (law of sines)',
          'law_sin(10, 30°, 90°)', '20')
def f_law_sin(a, A, B):
    a, A, B = _measure_args(a, A, B)
    if sp.sin(A).is_zero:
        raise CalcError('angle A must not be 0')
    return a * sp.sin(B) / sp.sin(A)


@register('triangle_area', 'trig', 'triangle_area(a, b, C)',
          'area from two sides and the angle between them', 'triangle_area(4, 5, 30°)', '5')
def f_triangle_area(a, b, C):
    a, b, C = _measure_args(a, b, C)
    return a * b * sp.sin(C) / 2


sympy_function('trigsimp', 'trigsimp', 'trig', 'trigsimp(expr)', 'simplify trigonometric '
               'expressions', 'trigsimp(sin(x)^2 + cos(x)^2)', '1')
sympy_function('expand_trig', 'expand_trig', 'trig', 'expand_trig(expr)',
               'expand sums and multiples of angles', 'expand_trig(sin(2x))',
               '2*sin(x)*cos(x)')


# --- functions and graphs -------------------------------------------------------------------

@register('domain', 'functions', 'domain(f, x)', 'real numbers where f is defined and '
          'continuous', 'domain(sqrt(x - 2), x)', 'interval(2, oo)')
def f_domain(f, x=None):
    from sympy.calculus.util import continuous_domain
    f = _expr(f, 'f')
    return continuous_domain(f, _symbol(x) if x is not None else _free_var(f), sp.S.Reals)


@register('range_of', 'functions', 'range_of(f, x) / range_of(f, x, a, b)',
          'set of values of f (on the interval a..b)', 'range_of(x^2 + 1, x)', 'interval(1, oo)')
def f_range_of(f, x=None, a=None, b=None):
    from sympy.calculus.util import function_range
    f = _expr(f, 'f')
    x = _symbol(x) if x is not None else _free_var(f)
    dom = sp.S.Reals if a is None else sp.Interval(_real(a, 'a'), _real(b, 'b'))
    return function_range(f, x, dom)


@register('inverse', 'functions', 'inverse(f, x)', 'inverse function(s), written in x',
          'inverse(2x + 3, x)', '[x/2 - 3/2]')
def f_inverse(f, x=None):
    f = _expr(f, 'f')
    x = _symbol(x) if x is not None else _free_var(f)
    y = sp.Dummy('y')
    return [s.xreplace({y: x}) for s in sp.solve(sp.Eq(y, f), x)]


@register('compose', 'functions', 'compose(f, g, x)', 'composition f(g(x))',
          'compose(x^2, x + 1, x)', '(x + 1)^2')
def f_compose(f, g, x):
    return _expr(f, 'f').subs(_symbol(x), _expr(g, 'g'))


def _numeric_value(f, x, v):
    try:
        r = f.evalf(STATE.precision, subs={x: v})
    except (TypeError, ValueError, ZeroDivisionError, ArithmeticError):
        return None
    if not r.is_number or r.has(sp.zoo, sp.nan, sp.oo, -sp.oo):
        return None
    if r.is_real is False:
        im = sp.im(r)
        if abs(im) > sp.Float(10) ** (-STATE.precision + 3) * max(1, abs(sp.re(r))):
            return None
        r = sp.re(r)
    try:
        return float(r)
    except (TypeError, ValueError, OverflowError):
        return None


@register('table', 'functions', 'table(f, x, a, b, step=1)', 'value table of f',
          'table(x^2, x, 0, 2)', 'x  x^2\n0  0\n1  1\n2  4')
def f_table(f, x, a, b, step=1):
    f, x = _expr(f, 'f'), _symbol(x)
    a, b, step = _real(a, 'a'), _real(b, 'b'), _real(step, 'step')
    if (step <= 0) == sp.true:
        raise CalcError('step must be positive')
    count = int(sp.floor((b - a) / step)) + 1
    if count > 1000:
        raise CalcError('table has more than 1000 rows')
    rows = [(sstr(x), sstr(f))]
    for i in range(max(count, 0)):
        xv = a + i * step
        try:
            yv = f.subs(x, xv)
            text = Formatter(STATE, False).one(yv) if yv.is_number else sstr(yv)
        except (TypeError, ValueError, ZeroDivisionError):
            text = 'undefined'
        if yv in (sp.zoo, sp.nan):
            text = 'undefined'
        rows.append((sstr(xv), text))
    width = max(len(r[0]) for r in rows)
    return Text('\n'.join(f'{r[0]:<{width}}  {r[1]}' for r in rows))


@register('plot', 'functions', 'plot(f, x, a=-10, b=10) / plot([f, g], x, a, b)',
          'text plot of one or more functions in the terminal', 'plot(x^2, x, -2, 2)', None)
def f_plot(f, x, a=-10, b=10):
    funcs = [_expr(e, 'f') for e in _seq(f, 'functions')] if isinstance(
        _unwrap(f), (list, tuple)) else [_expr(f, 'f')]
    if len(funcs) > 4:
        raise CalcError('plot at most 4 functions')
    x = _symbol(x)
    a, b = float(_real(a, 'a')), float(_real(b, 'b'))
    if not a < b:
        raise CalcError('plot needs a < b')
    cols = shutil.get_terminal_size((80, 24)).columns
    width = max(30, min(cols - 12, 100))
    height = 21
    xs = [a + (b - a) * i / (width - 1) for i in range(width)]
    series = [[_numeric_value(fn, x, sp.Float(v)) for v in xs] for fn in funcs]
    values = [y for s in series for y in s if y is not None and math.isfinite(y)]
    if not values:
        raise CalcError('plot: no real values in the interval')
    values.sort()
    # Clip extreme values (poles) so the rest of the graph stays readable.
    ymin = values[int(len(values) * 0.02)]
    ymax = values[max(int(len(values) * 0.98) - 1, int(len(values) * 0.02))]
    if ymax - ymin < 1e-12:
        ymin, ymax = values[0], values[-1]
    if ymax - ymin < 1e-12:
        ymin, ymax = ymin - 1, ymax + 1
    grid = [[' '] * width for _ in range(height)]

    def row_of(y):
        return int(round((ymax - y) / (ymax - ymin) * (height - 1)))

    if ymin <= 0 <= ymax:
        r0 = row_of(0)
        for c in range(width):
            grid[r0][c] = '-'
    if a <= 0 <= b:
        c0 = int(round((0 - a) / (b - a) * (width - 1)))
        for r in range(height):
            grid[r][c0] = '+' if grid[r][c0] == '-' else '|'
    marks = '*o+#'
    for k, s in enumerate(series):
        for c, y in enumerate(s):
            if y is None or not math.isfinite(y) or not ymin <= y <= ymax:
                continue
            grid[row_of(y)][c] = marks[k]
    label_w = 10
    lines = []
    for r in range(height):
        label = ''
        if r == 0:
            label = f'{ymax:.4g}'
        elif r == height - 1:
            label = f'{ymin:.4g}'
        lines.append(f'{label:>{label_w}} {"".join(grid[r])}')
    gap = max(1, width - len(f'{a:.4g}') - len(f'{b:.4g}'))
    lines.append(f'{"":>{label_w}} {a:<.4g}{"":>{gap}}{b:.4g}')
    if len(funcs) > 1:
        lines.append('  '.join(f'{marks[k]} {sstr(fn)}' for k, fn in enumerate(funcs)))
    return Text('\n'.join(lines))


@register('slope', 'functions', 'slope(f, x, a) / slope(P, Q)',
          'slope of f at x = a, or of the line through points P and Q', 'slope([1, 2], [3, 8])',
          '3')
def f_slope(*args):
    if len(args) == 2:
        (x1, y1), (x2, y2) = _point(args[0], 'P')[:2], _point(args[1], 'Q')[:2]
        if sp.simplify(x2 - x1) == 0:
            raise CalcError('vertical line: slope is undefined')
        return sp.simplify((y2 - y1) / (x2 - x1))
    if len(args) == 3:
        f, x, a = _expr(args[0], 'f'), _symbol(args[1]), _expr(args[2], 'a')
        return sp.simplify(sp.diff(f, x).subs(x, a))
    raise CalcError('usage: slope(f, x, a) or slope(P, Q)')


@register('tangent', 'functions', 'tangent(f, x, a)', 'tangent line of f at x = a',
          'tangent(x^2, x, 1)', '2*x - 1')
def f_tangent(f, x, a):
    f, x, a = _expr(f, 'f'), _symbol(x), _expr(a, 'a')
    k = sp.diff(f, x).subs(x, a)
    return sp.expand(k * (x - a) + f.subs(x, a))


@register('intersect', 'functions', 'intersect(f, g, x) / intersect(eq1, eq2) / '
          'intersect(A, B, ...)', 'intersection points of graphs or curves, or of sets',
          'intersect(x^2, x + 2, x)', '[(-1, 1), (2, 4)]', aliases=('intersection',))
def f_intersect(*args):
    vals = [_unwrap(a) for a in args]
    if vals and all(isinstance(v, sp.Set) for v in vals):
        return sp.Intersection(*vals)
    if len(vals) == 3 and isinstance(vals[2], sp.Symbol) and not isinstance(
            vals[0], sp.Equality):
        f, g, x = _expr(vals[0], 'f'), _expr(vals[1], 'g'), vals[2]
        xs = sp.solve(sp.Eq(f, g), x)
        pts = [(xv, sp.simplify(f.subs(x, xv))) for xv in xs]
        return sorted(pts, key=lambda p: sp.default_sort_key(p[0]))
    if len(vals) == 2:
        exprs = [_expr(v, 'curve') for v in vals]
        X, Y = sp.Symbol('x'), sp.Symbol('y')
        syms = set().union(*[e.free_symbols for e in exprs])
        if not syms <= {X, Y}:
            raise CalcError('curves must be equations in x and y')
        sols = sp.solve(exprs, [X, Y], dict=True)
        pts = [(s.get(X, X), s.get(Y, Y)) for s in sols]
        return sorted(pts, key=lambda p: sp.default_sort_key(p[0]))
    raise CalcError('usage: intersect(f, g, x), intersect(eq1, eq2) or intersect(A, B)')


# --- logarithms ----------------------------------------------------------------------------

@register('log', 'log', 'log(x) / log(x, b)', 'natural logarithm, or logarithm base b',
          'log(8, 2)', '3')
def f_log(x, b=None):
    x = _expr(x, 'x')
    if x.is_zero:
        raise CalcError('logarithm of 0 is undefined')
    if b is None:
        return sp.log(x)
    b = _expr(b, 'base')
    if b.is_number and (b.is_zero or b == 1):
        raise CalcError('invalid logarithm base')
    return sp.log(x, b)


@register('ln', 'log', 'ln(x)', 'natural logarithm', 'ln(e^3)', '3')
def f_ln(x):
    return f_log(x)


@register('lg', 'log', 'lg(x)', 'base-10 logarithm', 'lg(1000)', '3', aliases=('log10',))
def f_lg(x):
    return f_log(x, 10)


@register('log2', 'log', 'log2(x)', 'base-2 logarithm', 'log2(1024)', '10')
def f_log2(x):
    return f_log(x, 2)


@register('expand_log', 'log', 'expand_log(expr)', 'split logarithms of products and powers',
          'expand_log(log(x^2 y))', '2*log(x) + log(y)')
def f_expand_log(expr):
    return sp.expand_log(_expr(expr, 'expression'), force=True)


@register('logcombine', 'log', 'logcombine(expr)', 'combine logarithms into one',
          'logcombine(log(x) + 2 log(y))', 'log(x*y^2)')
def f_logcombine(expr):
    return sp.logcombine(_expr(expr, 'expression'), force=True)


# --- combinatorics ---------------------------------------------------------------------------

def _guard_int_arg(n, what, hi):
    if isinstance(n, sp.Basic) and n.is_Integer and abs(int(n)) > hi:
        raise CalcError(f'{what} must be at most {hi}')


@register('factorial', 'combinatorics', 'factorial(n)', 'n! (also written n!)', '10!',
          '3628800')
def f_factorial(n):
    n = _expr(n, 'n')
    _guard_int_arg(n, 'n', MAX_FACTORIAL)
    return sp.factorial(n)


@register('ncr', 'combinatorics', 'ncr(n, k)', 'combinations: n choose k', 'ncr(5, 2)', '10',
          aliases=('binomial', 'choose'))
def f_ncr(n, k):
    n, k = _expr(n, 'n'), _expr(k, 'k')
    _guard_int_arg(n, 'n', 10 ** 6)
    return sp.binomial(n, k)


@register('npr', 'combinatorics', 'npr(n, k)', 'permutations: ordered selections of k from n',
          'npr(5, 2)', '20')
def f_npr(n, k):
    n, k = _expr(n, 'n'), _expr(k, 'k')
    _guard_int_arg(n, 'n', 10 ** 6)
    return sp.ff(n, k)


@register('multinomial', 'combinatorics', 'multinomial(k1, k2, ...)',
          'arrangements (k1+k2+...)!/(k1!*k2!*...)', 'multinomial(2, 1, 1)', '12')
def f_multinomial(*ks):
    ks = [_int(k, 'k', 0, MAX_FACTORIAL) for k in _args_or_list(ks)]
    if sum(ks) > MAX_FACTORIAL:
        raise CalcError(f'total must be at most {MAX_FACTORIAL}')
    result = sp.factorial(sum(ks))
    for k in ks:
        result /= sp.factorial(k)
    return result


@register('catalan', 'combinatorics', 'catalan(n)', 'Catalan number', 'catalan(5)', '42')
def f_catalan(n):
    n = _expr(n, 'n')
    _guard_int_arg(n, 'n', 10 ** 5)
    return sp.catalan(n)


@register('stirling2', 'combinatorics', 'stirling2(n, k)',
          'Stirling number of the second kind (partitions of n items into k blocks)',
          'stirling2(5, 2)', '15')
def f_stirling2(n, k):
    from sympy.functions.combinatorial.numbers import stirling
    return stirling(_int(n, 'n', 0, 2000), _int(k, 'k', 0, 2000))


@register('stirling1', 'combinatorics', 'stirling1(n, k)',
          'unsigned Stirling number of the first kind (permutations with k cycles)',
          'stirling1(4, 2)', '11')
def f_stirling1(n, k):
    from sympy.functions.combinatorial.numbers import stirling
    return stirling(_int(n, 'n', 0, 2000), _int(k, 'k', 0, 2000), kind=1)


@register('bell', 'combinatorics', 'bell(n)', 'Bell number (partitions of a set of n)',
          'bell(5)', '52')
def f_bell(n):
    return sp.bell(_int(n, 'n', 0, 2000))


@register('partitions', 'combinatorics', 'partitions(n)', 'number of integer partitions of n',
          'partitions(10)', '42')
def f_partitions(n):
    n = _int(n, 'n', 0, 10 ** 6)
    if sympy_version() >= (1, 13):
        return sp.partition(n)
    from sympy.ntheory import npartitions  # fast here; slow sp.partition before 1.13
    return sp.Integer(npartitions(n))


@register('derangements', 'combinatorics', 'derangements(n)',
          'permutations with no fixed point (subfactorial !n)', 'derangements(4)', '9')
def f_derangements(n):
    return sp.subfactorial(_int(n, 'n', 0, MAX_FACTORIAL))


@register('fibonacci', 'combinatorics', 'fibonacci(n)', 'Fibonacci number F(n)',
          'fibonacci(20)', '6765', aliases=('fib',))
def f_fibonacci(n):
    n = _expr(n, 'n')
    _guard_int_arg(n, 'n', 10 ** 6)
    return sp.fibonacci(n)


@register('lucas', 'combinatorics', 'lucas(n)', 'Lucas number L(n)', 'lucas(10)', '123')
def f_lucas(n):
    return sp.lucas(_int(n, 'n', 0, 10 ** 6))


def _check_count(count, what):
    if count > 10_000:
        raise CalcError(f'{what}: more than 10000 results')


@register('combinations', 'combinatorics', 'combinations(list, k)', 'all selections of k elements',
          'combinations([1, 2, 3], 2)', '[(1, 2), (1, 3), (2, 3)]')
def f_combinations(items, k):
    import itertools
    items = _seq(items, 'list', 1000)
    k = _int(k, 'k', 0, len(items))
    _check_count(math.comb(len(items), k), 'combinations')
    return list(itertools.combinations(items, k))


@register('permutations', 'combinatorics', 'permutations(list, k=all)',
          'all ordered arrangements', 'permutations([1, 2, 3], 2)',
          '[(1, 2), (1, 3), (2, 1), (2, 3), (3, 1), (3, 2)]')
def f_permutations(items, k=None):
    import itertools
    items = _seq(items, 'list', 1000)
    k = len(items) if k is None else _int(k, 'k', 0, len(items))
    _check_count(math.perm(len(items), k), 'permutations')
    return list(itertools.permutations(items, k))


# --- descriptive statistics --------------------------------------------------------------------

def _data_or_rv(args):
    vals = [_unwrap(a) for a in args]
    if len(vals) == 1 and isinstance(vals[0], sp.Expr) and any(
            _is_random(s) for s in vals[0].free_symbols):
        return vals[0]
    return None


@register('mean', 'stats', 'mean(data) / mean(a, b, ...) / mean(X)',
          'arithmetic mean (expected value of a random variable X)', 'mean([2, 4, 9])', '5')
def f_mean(*args):
    rv = _data_or_rv(args)
    if rv is not None:
        from sympy import stats
        return stats.E(rv)
    data = _numbers(_args_or_list(args), 'data')
    return sp.Add(*data) / len(data)


@register('median', 'stats', 'median(data)', 'middle value', 'median([5, 1, 4, 2])', '3')
def f_median(*args):
    data = sorted(_reals(_args_or_list(args), 'data'), key=lambda v: v.evalf(30))
    n = len(data)
    return data[n // 2] if n % 2 else (data[n // 2 - 1] + data[n // 2]) / 2


@register('mode', 'stats', 'mode(data)', 'most common value(s)', 'mode([1, 2, 2, 3, 3])', '[2, 3]')
def f_mode(*args):
    data = _numbers(_args_or_list(args), 'data')
    counts = {}
    for v in data:
        counts[v] = counts.get(v, 0) + 1
    top = max(counts.values())
    modes = sorted((v for v, c in counts.items() if c == top), key=sp.default_sort_key)
    return modes[0] if len(modes) == 1 else modes


def _variance(data, sample):
    n = len(data)
    if sample and n < 2:
        raise CalcError('sample variance needs at least 2 values')
    m = sp.Add(*data) / n
    return sp.Add(*[(v - m) ** 2 for v in data]) / (n - 1 if sample else n)


@register('var', 'stats', 'var(data) / var(X)',
          'sample variance (n - 1), or variance of a random variable X',
          'var([2, 4, 4, 4, 5, 5, 7, 9])',
          '32/7 ≈ 4.57142857142857', aliases=('variance',))
def f_var(*args):
    rv = _data_or_rv(args)
    if rv is not None:
        from sympy import stats
        return sp.simplify(stats.variance(rv))
    return _variance(_reals(_args_or_list(args), 'data'), True)


@register('pvar', 'stats', 'pvar(data)', 'population variance (n)',
          'pvar([2, 4, 4, 4, 5, 5, 7, 9])', '4')
def f_pvar(*args):
    return _variance(_reals(_args_or_list(args), 'data'), False)


@register('std', 'stats', 'std(data) / std(X)',
          'sample standard deviation, or of a random variable X', 'std([2, 4, 4, 4, 5, 5, 7, 9])',
          '4*sqrt(14)/7 ≈ 2.1380899352994', aliases=('stdev', 'stddev'))
def f_std(*args):
    rv = _data_or_rv(args)
    if rv is not None:
        from sympy import stats
        return sp.sqrt(sp.simplify(stats.variance(rv)))
    return sp.sqrt(_variance(_reals(_args_or_list(args), 'data'), True))


@register('pstd', 'stats', 'pstd(data)', 'population standard deviation',
          'pstd([2, 4, 4, 4, 5, 5, 7, 9])', '2')
def f_pstd(*args):
    return sp.sqrt(_variance(_reals(_args_or_list(args), 'data'), False))


@register('range', 'stats', 'range(data)', 'max - min', 'range([4, 9, 1])', '8')
def f_range(*args):
    data = _reals(_args_or_list(args), 'data')
    return sp.Max(*data) - sp.Min(*data)


def _quantile(data, q):
    data = sorted(data, key=lambda v: v.evalf(30))
    q = _prob(q, 'q')
    h = (len(data) - 1) * q
    lo = sp.floor(h)
    hi = sp.ceiling(h)
    frac = h - lo
    return data[int(lo)] + frac * (data[int(hi)] - data[int(lo)])


@register('quantile', 'stats', 'quantile(data, q)',
          'q-quantile, linear interpolation between order statistics (as Excel/NumPy)',
          'quantile([1, 2, 3, 4, 5], 0.9)', '4.6')
def f_quantile(data, q):
    return _quantile(_reals(data, 'data'), q)


@register('quartiles', 'stats', 'quartiles(data)', 'Q1, Q2 (median), Q3 (as quantile)',
          'quartiles([1, 2, 3, 4, 5, 6, 7, 8])', '[11/4, 9/2, 25/4] = [2.75, 4.5, 6.25]')
def f_quartiles(*args):
    data = _reals(_args_or_list(args), 'data')
    return [_quantile(data, sp.Rational(k, 4)) for k in (1, 2, 3)]


@register('iqr', 'stats', 'iqr(data)', 'interquartile range Q3 - Q1',
          'iqr([1, 2, 3, 4, 5, 6, 7, 8])', '7/2 = 3.5')
def f_iqr(*args):
    data = _reals(_args_or_list(args), 'data')
    return _quantile(data, sp.Rational(3, 4)) - _quantile(data, sp.Rational(1, 4))


@register('gmean', 'stats', 'gmean(data)', 'geometric mean', 'gmean([2, 8])', '4')
def f_gmean(*args):
    data = _reals(_args_or_list(args), 'data')
    if any((v <= 0) == sp.true for v in data):
        raise CalcError('geometric mean needs positive values')
    return sp.root(sp.Mul(*data), len(data))


@register('hmean', 'stats', 'hmean(data)', 'harmonic mean', 'hmean([1, 4, 4])', '2')
def f_hmean(*args):
    data = _reals(_args_or_list(args), 'data')
    if any(v.is_zero for v in data):
        raise CalcError('harmonic mean needs nonzero values')
    return len(data) / sp.Add(*[1 / v for v in data])


@register('wmean', 'stats', 'wmean(values, weights)', 'weighted mean',
          'wmean([4, 5], [1, 3])', '19/4 = 4.75')
def f_wmean(values, weights):
    v, w = _numbers(values, 'values'), _numbers(weights, 'weights')
    if len(v) != len(w):
        raise CalcError('values and weights must have the same length')
    total = sp.Add(*w)
    if total.is_zero:
        raise CalcError('weights sum to 0')
    return sp.Add(*[a * b for a, b in zip(v, w)]) / total


@register('zscore', 'stats', 'zscore(x, mean, sd)', 'standard score (x - mean)/sd',
          'zscore(130, 100, 15)', '2')
def f_zscore(x, m, s):
    s = _expr(s, 'sd')
    if s.is_zero:
        raise CalcError('sd must not be 0')
    return (_expr(x, 'x') - _expr(m, 'mean')) / s


@register('freq', 'stats', 'freq(data)', 'frequency table {value: count}',
          'freq([3, 1, 3, 2, 3])', '{1: 1, 2: 1, 3: 3}')
def f_freq(*args):
    data = _args_or_list(args)
    counts = {}
    for v in data:
        counts[v] = counts.get(v, 0) + 1
    return dict(sorted(counts.items(), key=lambda kv: sp.default_sort_key(kv[0])))


@register('summary', 'stats', 'summary(data)', 'n, mean, sd, min, Q1, median, Q3, max',
          'summary([2, 4, 4, 5])',
          'n = 4, mean = 15/4 = 3.75, sd = sqrt(57)/6 ≈ 1.25830573921179, min = 2, '
          'Q1 = 7/2 = 3.5, median = 4, Q3 = 17/4 = 4.25, max = 5')
def f_summary(*args):
    data = _reals(_args_or_list(args), 'data')
    items = [('n', sp.Integer(len(data))), ('mean', sp.Add(*data) / len(data))]
    if len(data) > 1:
        items.append(('sd', sp.sqrt(_variance(data, True))))
    items += [('min', sp.Min(*data)), ('Q1', _quantile(data, sp.Rational(1, 4))),
              ('median', _quantile(data, sp.Rational(1, 2))),
              ('Q3', _quantile(data, sp.Rational(3, 4))), ('max', sp.Max(*data))]
    return Labeled(items)

# --- 2. Pure mathematics: number theory --------------------------------------------

def _big_int(n, what='n', bits=4096):
    n = _int(n, what)
    if abs(n).bit_length() > bits:
        raise CalcError(f'{what} is too large (limit {bits} bits)')
    return n


@register('isprime', 'numbertheory', 'isprime(n)', 'true if n is prime', 'isprime(97)', 'true')
def f_isprime(n):
    return sp.isprime(_big_int(n))


@register('nextprime', 'numbertheory', 'nextprime(n)', 'smallest prime greater than n',
          'nextprime(100)', '101')
def f_nextprime(n):
    return sp.nextprime(_big_int(n, bits=2048))


@register('prevprime', 'numbertheory', 'prevprime(n)', 'largest prime less than n',
          'prevprime(100)', '97')
def f_prevprime(n):
    return sp.prevprime(_big_int(n, bits=2048))


@register('prime', 'numbertheory', 'prime(n)', 'the n-th prime', 'prime(10)', '29')
def f_prime(n):
    return sp.prime(_int(n, 'n', 1, 10 ** 8))


@register('primepi', 'numbertheory', 'primepi(n)', 'number of primes <= n', 'primepi(100)', '25')
def f_primepi(n):
    return sp.primepi(_int(n, 'n', 0, 10 ** 11))


@register('primes', 'numbertheory', 'primes(a, b)', 'list of primes in a..b',
          'primes(10, 30)', '[11, 13, 17, 19, 23, 29]')
def f_primes(a, b):
    a, b = _int(a, 'a'), _int(b, 'b')
    if b - a > 10 ** 7:
        raise CalcError('interval is longer than 10000000')
    result = list(sp.primerange(a, b + 1))
    if len(result) > MAX_ITEMS:
        raise CalcError(f'more than {MAX_ITEMS} primes')
    return result


@register('factorint', 'numbertheory', 'factorint(n)', 'prime factorization {prime: exponent} '
          '(factor(n) shows it as a product)', 'factorint(360)', '{2: 3, 3: 2, 5: 1}')
def f_factorint(n):
    n = _big_int(n, bits=512)
    return dict(sorted(sp.factorint(n).items()))


@register('primefactors', 'numbertheory', 'primefactors(n)', 'distinct prime factors',
          'primefactors(360)', '[2, 3, 5]')
def f_primefactors(n):
    return sp.primefactors(_big_int(n, bits=512))


@register('divisors', 'numbertheory', 'divisors(n)', 'all positive divisors', 'divisors(28)',
          '[1, 2, 4, 7, 14, 28]')
def f_divisors(n):
    n = _big_int(n, bits=512)
    if sp.divisor_count(n) > MAX_ITEMS:
        raise CalcError(f'more than {MAX_ITEMS} divisors')
    return sp.divisors(n)


@register('divisor_count', 'numbertheory', 'divisor_count(n)', 'number of divisors',
          'divisor_count(360)', '24')
def f_divisor_count(n):
    return sp.divisor_count(_big_int(n, bits=512))


@register('divisor_sigma', 'numbertheory', 'divisor_sigma(n, k=1)', 'sum of the k-th powers '
          'of the divisors', 'divisor_sigma(28)', '56')
def f_divisor_sigma(n, k=1):
    return sp.divisor_sigma(_big_int(n, bits=512), _int(k, 'k', 0, 100))


@register('gcd', 'numbertheory', 'gcd(a, b, ...)', 'greatest common divisor (also of '
          'polynomials)', 'gcd(84, 36)', '12')
def f_gcd(*args):
    items = [_expr(a) for a in _args_or_list(args)]
    if len(items) < 1:
        raise CalcError('gcd needs values')
    return reduce(sp.gcd, items)


@register('lcm', 'numbertheory', 'lcm(a, b, ...)', 'least common multiple', 'lcm(4, 6, 10)',
          '60')
def f_lcm(*args):
    items = [_expr(a) for a in _args_or_list(args)]
    if len(items) < 1:
        raise CalcError('lcm needs values')
    return reduce(sp.lcm, items)


@register('egcd', 'numbertheory', 'egcd(a, b)',
          'extended Euclid: (s, t, g) with s*a + t*b = g = gcd(a, b)', 'egcd(240, 46)',
          '(-9, 47, 2)')
def f_egcd(a, b):
    return sp.gcdex(_int(a, 'a'), _int(b, 'b'))


@register('totient', 'numbertheory', 'totient(n)', "Euler's phi: numbers <= n coprime to n",
          'totient(36)', '12', aliases=('phi',))
def f_totient(n):
    return sp.totient(_big_int(n, bits=512))


@register('mobius', 'numbertheory', 'mobius(n)', 'Möbius function', 'mobius(30)', '-1')
def f_mobius(n):
    return sp.mobius(_big_int(n, bits=512))


@register('invmod', 'numbertheory', 'invmod(a, m)', 'inverse of a modulo m',
          'invmod(3, 11)', '4', aliases=('mod_inverse',))
def f_invmod(a, m):
    a, m = _int(a, 'a'), _int(m, 'm', 2)
    if math.gcd(a, m) != 1:
        raise CalcError(f'{a} has no inverse modulo {m}')
    return pow(a, -1, m)


@register('powmod', 'numbertheory', 'powmod(a, b, m)', 'a^b mod m (fast, also huge b)',
          'powmod(2, 10^18, 1000000007)', '719476260')
def f_powmod(a, b, m):
    a, b, m = _big_int(a, 'a'), _big_int(b, 'b', 65536), _big_int(m, 'm')
    if m == 0:
        raise CalcError('modulus must not be 0')
    if b < 0 and math.gcd(a, m) != 1:
        raise CalcError('negative exponent needs a and m coprime')
    return pow(a, b, m)


@register('crt', 'numbertheory', 'crt(remainders, moduli)',
          'Chinese remainder theorem: (x, M) with x = r_i mod m_i', 'crt([2, 3, 2], [3, 5, 7])',
          '(23, 105)')
def f_crt(remainders, moduli):
    from sympy.ntheory.modular import crt
    r = [_int(v, 'remainder') for v in _seq(remainders, 'remainders')]
    m = [_int(v, 'modulus', 1) for v in _seq(moduli, 'moduli')]
    if len(r) != len(m) or not r:
        raise CalcError('remainders and moduli must have the same length')
    result = crt(m, r)
    if result is None:
        raise CalcError('the congruences have no common solution')
    return (result[0], result[1])


@register('congruence', 'numbertheory', 'congruence(a, b, m)', 'all x mod m with a*x = b (mod m)',
          'congruence(6, 4, 10)', '[4, 9]')
def f_congruence(a, b, m):
    a, b, m = _int(a, 'a'), _int(b, 'b'), _int(m, 'm', 1)
    g = math.gcd(a, m)
    if b % g:
        return []
    a2, b2, m2 = a // g, b // g, m // g
    x0 = (b2 * pow(a2, -1, m2)) % m2 if m2 > 1 else 0
    if g > MAX_ITEMS:
        raise CalcError('too many solutions')
    return [x0 + k * m2 for k in range(g)]


@register('legendre', 'numbertheory', 'legendre(a, p)', 'Legendre symbol (a/p)',
          'legendre(2, 7)', '1')
def f_legendre(a, p):
    from sympy.ntheory import legendre_symbol
    p = _big_int(p, 'p')
    if p < 3 or not sp.isprime(p):
        raise CalcError('p must be an odd prime')
    return legendre_symbol(_int(a, 'a') % p, p)


@register('jacobi', 'numbertheory', 'jacobi(a, n)', 'Jacobi symbol (a/n), n odd',
          'jacobi(2, 15)', '1')
def f_jacobi(a, n):
    from sympy.ntheory import jacobi_symbol
    n = _big_int(n, 'n')
    if n < 1 or n % 2 == 0:
        raise CalcError('n must be a positive odd integer')
    return jacobi_symbol(_int(a, 'a') % n, n)


@register('primitive_root', 'numbertheory', 'primitive_root(n)', 'smallest primitive root mod n',
          'primitive_root(17)', '3')
def f_primitive_root(n):
    from sympy.ntheory import primitive_root
    r = primitive_root(_big_int(n, bits=256))
    if r is None:
        raise CalcError('no primitive root exists')
    return r


@register('mult_order', 'numbertheory', 'mult_order(a, n)', 'multiplicative order of a mod n',
          'mult_order(2, 7)', '3')
def f_mult_order(a, n):
    from sympy.ntheory import n_order
    a, n = _big_int(a, 'a', 256), _big_int(n, 'n', 256)
    if math.gcd(a, n) != 1:
        raise CalcError('a and n must be coprime')
    return n_order(a, n)


@register('dlog', 'numbertheory', 'dlog(b, a, n)', 'discrete logarithm: x with b^x = a (mod n)',
          'dlog(3, 13, 17)', '4', aliases=('discrete_log',))
def f_dlog(b, a, n):
    from sympy.ntheory import discrete_log
    return discrete_log(_big_int(n, 'n', 128), _int(a, 'a'), _int(b, 'b'))


@register('is_square', 'numbertheory', 'is_square(n)', 'true if n is a perfect square',
          'is_square(144)', 'true')
def f_is_square(n):
    n = _big_int(n, bits=100_000)
    return n >= 0 and math.isqrt(n) ** 2 == n


@register('isqrt', 'numbertheory', 'isqrt(n)', 'integer square root floor(sqrt(n))',
          'isqrt(99)', '9')
def f_isqrt(n):
    n = _big_int(n, bits=100_000)
    if n < 0:
        raise CalcError('n must not be negative')
    return math.isqrt(n)


@register('digits', 'numbertheory', 'digits(n, b=10)', 'digits of n in base b',
          'digits(2024, 2)', '[1, 1, 1, 1, 1, 1, 0, 1, 0, 0, 0]')
def f_digits(n, b=10):
    n, b = abs(_big_int(n, bits=100_000)), _int(b, 'base', 2, 10 ** 6)
    if n == 0:
        return [0]
    out = []
    while n:
        n, d = divmod(n, b)
        out.append(d)
    return out[::-1]


@register('digit_sum', 'numbertheory', 'digit_sum(n, b=10)', 'sum of the digits',
          'digit_sum(2024)', '8')
def f_digit_sum(n, b=10):
    return sum(f_digits(n, b))


@register('is_perfect', 'numbertheory', 'is_perfect(n)', 'true if n equals the sum of its '
          'proper divisors', 'is_perfect(28)', 'true')
def f_is_perfect(n):
    n = _big_int(n, bits=512)
    return n > 0 and sp.divisor_sigma(n) == 2 * n


@register('collatz', 'numbertheory', 'collatz(n)', 'Collatz sequence from n down to 1',
          'collatz(6)', '[6, 3, 10, 5, 16, 8, 4, 2, 1]')
def f_collatz(n):
    n = _big_int(n, bits=1024)
    if n < 1:
        raise CalcError('n must be positive')
    seq = [n]
    while n != 1:
        if len(seq) > MAX_ITERATIONS:
            raise CalcError(f'more than {MAX_ITERATIONS} steps')
        n = n // 2 if n % 2 == 0 else 3 * n + 1
        seq.append(n)
    return seq


# --- abstract algebra: groups, rings, fields, Galois theory ------------------------------

def _perm(v, what='permutation'):
    from sympy.combinatorics import Permutation
    v = _unwrap(v)
    if isinstance(v, Permutation):
        return v
    raise CalcError(f'{what} must be a permutation, e.g. perm([1, 2, 0])')


def _group(v, what='group'):
    v = _unwrap(v)
    if getattr(v, 'is_group', False):
        return v
    raise CalcError(f'{what} must be a group, e.g. symmetric_group(4)')


@register('perm', 'groups', 'perm([images]) / perm([[cycle], ...])',
          'permutation of 0..n-1 from images or cycles; p*q applies p first, p^-1 is the inverse',
          'perm([1, 2, 0]) * perm([1, 0, 2])', '(1 2)')
def f_perm(spec, size=None):
    from sympy.combinatorics import Permutation
    items = _seq(spec, 'permutation', 1000)
    n = None if size is None else _int(size, 'size', 1, 1000)
    if items and all(isinstance(c, (list, tuple)) for c in items):
        cycles = [[_int(i, 'element', 0, 999) for i in c] for c in items]
        return Permutation(cycles, size=n) if n else Permutation(cycles)
    arr = [_int(i, 'element', 0, 999) for i in items]
    if sorted(arr) != list(range(len(arr))):
        raise CalcError('a permutation must list each of 0..n-1 exactly once')
    return Permutation(arr, size=n) if n else Permutation(arr)


@register('cycles', 'groups', 'cycles(p)', 'cycle notation of a permutation as lists',
          'cycles(perm([1, 2, 0, 4, 3]))', '[[0, 1, 2], [3, 4]]')
def f_cycles(p):
    return _perm(p).cyclic_form


@register('perm_sign', 'groups', 'perm_sign(p)', 'sign of a permutation (+1 even, -1 odd)',
          'perm_sign(perm([1, 0, 2]))', '-1')
def f_perm_sign(p):
    return _perm(p).signature()


@register('order', 'groups', 'order(p) / order(G) / order(a, n)',
          'order of a permutation, group, or of a modulo n', 'order(symmetric_group(4))', '24')
def f_order(x, n=None):
    if n is not None:
        return f_mult_order(x, n)
    x = _unwrap(x)
    if getattr(x, 'is_group', False):
        return x.order()
    return _perm(x).order()


def _named_group(kind, n):
    from sympy.combinatorics import named_groups
    n = _int(n, 'n', 1, 30)
    if kind == 'dihedral' and n < 1:
        raise CalcError('n must be at least 1')
    return {'symmetric': named_groups.SymmetricGroup, 'alternating': named_groups.AlternatingGroup,
            'cyclic': named_groups.CyclicGroup, 'dihedral': named_groups.DihedralGroup}[kind](n)


@register('symmetric_group', 'groups', 'symmetric_group(n)', 'symmetric group S_n',
          'symmetric_group(3)', 'group of order 6 generated by (0 1 2), (0 1)')
def f_symmetric_group(n):
    return _named_group('symmetric', n)


@register('alternating_group', 'groups', 'alternating_group(n)', 'alternating group A_n',
          'order(alternating_group(5))', '60')
def f_alternating_group(n):
    return _named_group('alternating', n)


@register('cyclic_group', 'groups', 'cyclic_group(n)', 'cyclic group C_n',
          'is_cyclic(cyclic_group(6))', 'true')
def f_cyclic_group(n):
    return _named_group('cyclic', n)


@register('dihedral_group', 'groups', 'dihedral_group(n)',
          'dihedral group D_n, symmetries of a regular n-gon (order 2n)',
          'order(dihedral_group(4))', '8')
def f_dihedral_group(n):
    return _named_group('dihedral', n)


@register('group', 'groups', 'group(p1, p2, ...)', 'group generated by permutations',
          'order(group(perm([1, 0, 2, 3]), perm([1, 2, 3, 0])))', '24')
def f_group(*perms):
    from sympy.combinatorics import Permutation, PermutationGroup
    perms = [_perm(p) for p in _args_or_list(perms)]
    if not perms:
        raise CalcError('group needs at least one permutation')
    size = max(p.size for p in perms)
    return PermutationGroup([p if p.size == size else Permutation(p.cyclic_form, size=size)
                             for p in perms])


@register('is_abelian', 'groups', 'is_abelian(G)', 'true if the group is commutative',
          'is_abelian(dihedral_group(4))', 'false')
def f_is_abelian(G):
    return _group(G).is_abelian


@register('is_cyclic', 'groups', 'is_cyclic(G)', 'true if one element generates the group',
          'is_cyclic(symmetric_group(3))', 'false')
def f_is_cyclic(G):
    return _group(G).is_cyclic


@register('is_solvable', 'groups', 'is_solvable(G)', 'true if the group is solvable',
          'is_solvable(symmetric_group(5))', 'false')
def f_is_solvable(G):
    return _group(G).is_solvable


@register('center', 'groups', 'center(G)', 'center of the group (elements commuting with all)',
          'order(center(dihedral_group(4)))', '2')
def f_center(G):
    return _group(G).center()


@register('elements', 'groups', 'elements(G)', 'all elements of a group (order <= 5000)',
          'elements(cyclic_group(3))', '[(), (0 1 2), (0 2 1)]')
def f_elements(G):
    G = _group(G)
    if G.order() > 5000:
        raise CalcError('group has more than 5000 elements')
    return sorted(G.elements, key=lambda p: (p.order(), p.array_form))


@register('factor_mod', 'groups', 'factor_mod(p, m)', 'factor a polynomial over the field '
          'of integers mod a prime m', 'factor_mod(x^2 + 1, 5)', '(x - 2)*(x + 2)')
def f_factor_mod(p, m):
    m = _int(m, 'm', 2, 10 ** 9)
    if not sp.isprime(m):
        raise CalcError('m must be prime')
    return sp.factor(_expr(p, 'polynomial'), modulus=m)


@register('is_irreducible', 'groups', 'is_irreducible(p, x, m=0)',
          'true if p cannot be factored over the rationals (or mod prime m)',
          'is_irreducible(x^2 + 1, x, 5)', 'false')
def f_is_irreducible(p, x=None, m=0):
    p = _expr(p, 'polynomial')
    x = _symbol(x) if x is not None else _free_var(p)
    m = _int(m, 'm', 0, 10 ** 9)
    if m:
        if not sp.isprime(m):
            raise CalcError('m must be prime')
        return sp.Poly(p, x, modulus=m).is_irreducible
    return sp.Poly(p, x).is_irreducible


@register('minpoly', 'groups', 'minpoly(a, x)', 'minimal polynomial of an algebraic number',
          'minpoly(sqrt(2) + sqrt(3), x)', 'x^4 - 10*x^2 + 1')
def f_minpoly(a, x=None):
    x = _symbol(x) if x is not None else sp.Symbol('x')
    return sp.minimal_polynomial(_number(a, 'number'), x)


def _galois(p, x):
    try:
        from sympy.polys.numberfields.galoisgroups import galois_group
    except ImportError:
        raise CalcError('Galois groups need SymPy 1.12 or newer') from None
    p = _expr(p, 'polynomial')
    x = _symbol(x) if x is not None else _free_var(p)
    poly = sp.Poly(p, x)
    if not 1 <= poly.degree() <= 6:
        raise CalcError('Galois groups are supported for degree 1 to 6')
    if not poly.is_irreducible:
        raise CalcError('the polynomial must be irreducible over the rationals')
    return galois_group(poly, by_name=True)[0], galois_group(poly)[0]


@register('galois_group', 'groups', 'galois_group(p, x)',
          'Galois group of an irreducible polynomial of degree <= 6 (SymPy >= 1.12)',
          'galois_group(x^4 - 2, x)', 'D4')
def f_galois_group(p, x=None):
    name, _ = _galois(p, x)
    return Text(getattr(name, 'name', str(name)))


@register('solvable_by_radicals', 'groups', 'solvable_by_radicals(p, x)',
          'true if the roots can be written with radicals (Galois group solvable)',
          'solvable_by_radicals(x^5 - x - 1, x)', 'false')
def f_solvable_by_radicals(p, x=None):
    _, group = _galois(p, x)
    return group.is_solvable


# --- set theory --------------------------------------------------------------------------

@register('interval', 'sets', 'interval(a, b)', 'closed interval [a, b]',
          'interval(0, 1) | interval(2, 3)', 'Union(interval(0, 1), interval(2, 3))',
          aliases=('Interval',))
def f_interval(a, b):
    return sp.Interval(_real_or_inf(a), _real_or_inf(b))


def _real_or_inf(v):
    v = _expr(v, 'bound')
    if v in (sp.oo, -sp.oo):
        return v
    return _real(v, 'bound')


@register('interval_open', 'sets', 'interval_open(a, b)', 'open interval (a, b)',
          '2 in interval_open(0, 2)', 'false')
def f_interval_open(a, b):
    return sp.Interval.open(_real_or_inf(a), _real_or_inf(b))


@register('interval_lopen', 'sets', 'interval_lopen(a, b)', 'interval (a, b]',
          '0 in interval_lopen(0, 1)', 'false')
def f_interval_lopen(a, b):
    return sp.Interval.Lopen(_real_or_inf(a), _real_or_inf(b))


@register('interval_ropen', 'sets', 'interval_ropen(a, b)', 'interval [a, b)',
          '0 in interval_ropen(0, 1)', 'true')
def f_interval_ropen(a, b):
    return sp.Interval.Ropen(_real_or_inf(a), _real_or_inf(b))


@register('union', 'sets', 'union(A, B, ...)', 'union (also A | B)', 'union({1, 2}, {2, 3})',
          '{1, 2, 3}', aliases=('Union',))
def f_union(*sets):
    return sp.Union(*[_set(s) for s in _args_list_sets(sets)])


def _args_list_sets(args):
    vals = [_unwrap(a) for a in args]
    if not vals:
        raise CalcError('needs at least one set')
    return vals


@register('difference', 'sets', 'difference(A, B)', 'elements of A not in B (also A - B)',
          'difference({1, 2, 3}, {2})', '{1, 3}')
def f_difference(a, b):
    return sp.Complement(_set(a), _set(b))


@register('symdiff', 'sets', 'symdiff(A, B)', 'symmetric difference', 'symdiff({1, 2}, {2, 3})',
          '{1, 3}')
def f_symdiff(a, b):
    return sp.SymmetricDifference(_set(a), _set(b))


@register('complement', 'sets', 'complement(A, U=Reals)', 'complement of A in U',
          'complement(interval(0, 1))', 'Union(interval_ropen(-oo, 0), interval_lopen(1, oo))')
def f_complement(a, universe=None):
    u = sp.S.Reals if universe is None else _set(universe, 'universe')
    return sp.Complement(u, _set(a))


@register('powerset', 'sets', 'powerset(A)', 'set of all subsets (at most 16 elements)',
          'card(powerset({1, 2, 3}))', '8')
def f_powerset(a):
    a = _set(a)
    if not isinstance(a, sp.FiniteSet) or len(a) > 16:
        raise CalcError('powerset needs a finite set with at most 16 elements')
    return a.powerset()


@register('card', 'sets', 'card(A)', 'number of elements of a finite set (cardinality)',
          'card({1, 2, 2, 3})', '3', aliases=('cardinality',))
def f_card(a):
    a = _set(a)
    if isinstance(a, sp.FiniteSet):
        return len(a)
    if a.is_empty:
        return 0
    if a in (sp.S.Naturals, sp.S.Naturals0, sp.S.Integers, sp.S.Rationals):
        return Text('countably infinite (aleph-null)')
    if isinstance(a, sp.Interval) or a in (sp.S.Reals, sp.S.Complexes):
        return Text('uncountable (continuum)')
    raise CalcError('cardinality is only computed for finite sets and standard number sets')


@register('is_subset', 'sets', 'is_subset(A, B)', 'true if every element of A is in B',
          'is_subset({1, 2}, interval(0, 5))', 'true')
def f_is_subset(a, b):
    r = _set(a).is_subset(_set(b))
    if r is None:
        raise CalcError('could not decide')
    return r


@register('is_disjoint', 'sets', 'is_disjoint(A, B)', 'true if A and B have no common element',
          'is_disjoint({1, 2}, {3})', 'true')
def f_is_disjoint(a, b):
    r = sp.Intersection(_set(a), _set(b)).is_empty
    if r is None:
        raise CalcError('could not decide')
    return r


@register('measure', 'sets', 'measure(A)', 'length (Lebesgue measure) of a subset of the reals',
          'measure(interval(0, 1) | interval(2, 5))', '4')
def f_measure(a):
    return _set(a).measure


@register('cartesian', 'sets', 'cartesian(A, B)', 'Cartesian product as a list of pairs',
          'cartesian({1, 2}, {3})', '[(1, 3), (2, 3)]')
def f_cartesian(a, b):
    a, b = _set(a), _set(b)
    if not (isinstance(a, sp.FiniteSet) and isinstance(b, sp.FiniteSet)):
        raise CalcError('cartesian needs finite sets (A*B gives the symbolic product)')
    _check_count(len(a) * len(b), 'cartesian')
    return [(x, y) for x in sorted(a, key=sp.default_sort_key)
            for y in sorted(b, key=sp.default_sort_key)]


# --- logic and Boolean algebra --------------------------------------------------------------

def _logic(v, what='formula'):
    v = _unwrap(v)
    if v in (True, False):
        return sp.true if v else sp.false
    if isinstance(v, (Boolean, sp.Symbol)):
        return v
    raise CalcError(f'{what} must be a logical formula such as p & ~q')


@register('implies', 'logic', 'implies(a, b)', 'implication a -> b', 'implies(true, false)',
          'false')
def f_implies(a, b):
    return sp.Implies(_logic(a), _logic(b))


@register('equivalent', 'logic', 'equivalent(a, b)', 'equivalence a <-> b',
          'is_tautology(equivalent(~(p & q), ~p | ~q))', 'true', aliases=('iff',))
def f_equivalent(a, b):
    return sp.Equivalent(_logic(a), _logic(b))


@register('xor', 'logic', 'xor(a, b)', 'exclusive or; bitwise for integers', 'xor(12, 10)', '6')
def f_xor(a, b):
    a, b = _unwrap(a), _unwrap(b)
    if _is_int(a) and _is_int(b):
        return int(a) ^ int(b)
    return sp.Xor(_logic(a), _logic(b))


@register('nand', 'logic', 'nand(a, b)', 'not (a and b)', 'nand(true, true)', 'false')
def f_nand(a, b):
    return sp.Nand(_logic(a), _logic(b))


@register('nor', 'logic', 'nor(a, b)', 'not (a or b)', 'nor(false, false)', 'true')
def f_nor(a, b):
    return sp.Nor(_logic(a), _logic(b))


@register('simplify_logic', 'logic', 'simplify_logic(f)', 'simplest equivalent formula',
          'simplify_logic((p & q) | (p & ~q))', 'p')
def f_simplify_logic(f):
    return sp.simplify_logic(_logic(f))


@register('to_cnf', 'logic', 'to_cnf(f)', 'conjunctive normal form', 'to_cnf(p | (q & r))',
          '(p | q) & (p | r)')
def f_to_cnf(f):
    return sp.to_cnf(_logic(f))


@register('to_dnf', 'logic', 'to_dnf(f)', 'disjunctive normal form', 'to_dnf(p & (q | r))',
          '(p & q) | (p & r)')
def f_to_dnf(f):
    return sp.to_dnf(_logic(f))


def _logic_vars(f):
    syms = sorted(f.free_symbols, key=lambda s: s.name)
    if len(syms) > 10:
        raise CalcError('at most 10 variables')
    return syms


@register('truth_table', 'logic', 'truth_table(f)', 'truth table (1 = true, 0 = false)',
          'truth_table(p & ~q)', 'p q | p & ~q\n0 0 | 0\n0 1 | 0\n1 0 | 1\n1 1 | 0')
def f_truth_table(f):
    from itertools import product as iproduct
    f = _logic(f)
    syms = _logic_vars(f)
    head = ' '.join(s.name for s in syms) + ' | ' + sstr(f)
    lines = [head]
    for values in iproduct([False, True], repeat=len(syms)):
        value = f.xreplace(dict(zip(syms, [sp.true if v else sp.false for v in values])))
        cells = ' '.join(str(int(v)).rjust(len(s.name)) for s, v in zip(syms, values))
        lines.append(f'{cells} | {1 if value == sp.true else 0}')
    return Text('\n'.join(lines))


@register('satisfiable', 'logic', 'satisfiable(f)', 'a model making f true, or false if none',
          'satisfiable(p & ~q)', '{p: true, q: false}')
def f_satisfiable(f):
    model = sp.satisfiable(_logic(f))
    if model is False:
        return False
    return dict(sorted(model.items(), key=lambda kv: kv[0].name))


@register('is_tautology', 'logic', 'is_tautology(f)', 'true if f is true in every model '
          '(valid)', 'is_tautology(p | ~p)', 'true')
def f_is_tautology(f):
    return sp.satisfiable(sp.Not(_logic(f))) is False


@register('is_contradiction', 'logic', 'is_contradiction(f)', 'true if f is never true',
          'is_contradiction(p & ~p)', 'true')
def f_is_contradiction(f):
    return sp.satisfiable(_logic(f)) is False


@register('entails', 'logic', 'entails([premises], conclusion)',
          'true if the conclusion follows from the premises (propositional logic)',
          'entails([p, implies(p, q)], q)', 'true')
def f_entails(premises, conclusion):
    prem = [_logic(p, 'premise') for p in _seq(premises, 'premises')]
    return sp.satisfiable(sp.And(*prem, sp.Not(_logic(conclusion, 'conclusion')))) is False


# --- topology ----------------------------------------------------------------------------

@register('closure', 'topology', 'closure(A)', 'closure of a subset of the reals',
          'closure(interval_open(0, 1))', 'interval(0, 1)')
def f_closure(a):
    return _set(a).closure


@register('interior', 'topology', 'interior(A)', 'interior of a subset of the reals',
          'interior(interval(0, 1))', 'interval_open(0, 1)')
def f_interior(a):
    return _set(a).interior


@register('boundary', 'topology', 'boundary(A)', 'boundary of a subset of the reals',
          'boundary(interval_ropen(0, 1))', '{0, 1}')
def f_boundary(a):
    return _set(a).boundary


@register('is_open', 'topology', 'is_open(A)', 'true if A is open in the reals',
          'is_open(interval_open(0, 1))', 'true')
def f_is_open(a):
    r = _set(a).is_open
    if r is None:
        raise CalcError('could not decide')
    return r


@register('is_closed', 'topology', 'is_closed(A)', 'true if A is closed in the reals',
          'is_closed(interval(0, 1))', 'true')
def f_is_closed(a):
    r = _set(a).is_closed
    if r is None:
        raise CalcError('could not decide')
    return r


@register('is_compact', 'topology', 'is_compact(A)',
          'true if A is closed and bounded (Heine-Borel, subsets of the reals)',
          'is_compact(interval(0, 1))', 'true')
def f_is_compact(a):
    a = _set(a)
    if a.is_empty:
        return True
    closed = a.is_closed
    if closed is None:
        raise CalcError('could not decide')
    return bool(closed) and a.inf.is_finite is True and a.sup.is_finite is True


@register('euler_char', 'topology', 'euler_char(V, E, F)', 'Euler characteristic V - E + F',
          'euler_char(8, 12, 6)', '2')
def f_euler_char(V, E, F):
    return _expr(V, 'V') - _expr(E, 'E') + _expr(F, 'F')


# --- graph theory ----------------------------------------------------------------------------

def _graph(edges, weighted=False):
    """Undirected graph from [[u, v], ...] or [[u, v, weight], ...]."""
    items = _seq(edges, 'edge list', 20_000)
    adj = {}
    for e in items:
        e = _unwrap(e)
        if not isinstance(e, (list, tuple)) or len(e) not in (1, 2, 3):
            raise CalcError('edges must be [u, v] or [u, v, weight] (or [v] for a lone vertex)')
        if len(e) == 1:
            adj.setdefault(e[0], {})
            continue
        u, v = e[0], e[1]
        w = _real(e[2], 'weight') if len(e) == 3 else sp.Integer(1)
        if weighted and (w < 0) == sp.true:
            raise CalcError('weights must not be negative')
        adj.setdefault(u, {})
        adj.setdefault(v, {})
        if v not in adj[u] or (w < adj[u][v]) == sp.true:
            adj[u][v] = w
            adj[v][u] = w
    if len(adj) > 5000:
        raise CalcError('graph has more than 5000 vertices')
    return adj


def _sorted_vertices(adj):
    return sorted(adj, key=sp.default_sort_key)


def _components(adj):
    seen, comps = set(), []
    for s in _sorted_vertices(adj):
        if s in seen:
            continue
        comp, stack = [], [s]
        seen.add(s)
        while stack:
            u = stack.pop()
            comp.append(u)
            for v in adj[u]:
                if v not in seen:
                    seen.add(v)
                    stack.append(v)
        comps.append(sorted(comp, key=sp.default_sort_key))
    return comps


@register('vertices', 'graphs', 'vertices(G)', 'vertices of a graph given as an edge list',
          'vertices([[1, 2], [2, 3]])', '[1, 2, 3]')
def f_vertices(G):
    return _sorted_vertices(_graph(G))


@register('degrees', 'graphs', 'degrees(G)', 'degree of each vertex',
          'degrees([[1, 2], [2, 3], [3, 1], [3, 4]])', '{1: 2, 2: 2, 3: 3, 4: 1}')
def f_degrees(G):
    adj = _graph(G)
    return {v: sum(2 if u == v else 1 for u in adj[v]) for v in _sorted_vertices(adj)}


@register('adjacency', 'graphs', 'adjacency(G)', 'adjacency matrix (vertices in sorted order)',
          'adjacency([[1, 2], [2, 3]])', '[[0, 1, 0], [1, 0, 1], [0, 1, 0]]')
def f_adjacency(G):
    adj = _graph(G)
    vs = _sorted_vertices(adj)
    if len(vs) > MAX_MATRIX_DIM:
        raise CalcError(f'more than {MAX_MATRIX_DIM} vertices')
    return sp.ImmutableMatrix([[1 if v in adj[u] else 0 for v in vs] for u in vs])


@register('shortest_path', 'graphs', 'shortest_path(G, a, b)',
          'shortest path (Dijkstra; weights >= 0, default 1)',
          'shortest_path([[1, 2, 7], [1, 3, 2], [3, 2, 3]], 1, 2)',
          'distance = 5, path = [1, 3, 2]')
def f_shortest_path(G, a, b):
    import heapq
    adj = _graph(G, weighted=True)
    a, b = _unwrap(a), _unwrap(b)
    if a not in adj or b not in adj:
        raise CalcError('both vertices must be in the graph')
    dist = {a: sp.Integer(0)}
    prev = {}
    heap = [(0.0, 0, a)]
    counter = 1
    done = set()
    while heap:
        _, _, u = heapq.heappop(heap)
        if u in done:
            continue
        done.add(u)
        if u == b:
            break
        for v, w in adj[u].items():
            nd = dist[u] + w
            if v not in dist or (nd < dist[v]) == sp.true:
                dist[v] = nd
                prev[v] = u
                heapq.heappush(heap, (float(nd), counter, v))
                counter += 1
    if b not in dist:
        return Labeled([('distance', sp.oo), ('path', [])])
    path = [b]
    while path[-1] != a:
        path.append(prev[path[-1]])
    return Labeled([('distance', dist[b]), ('path', path[::-1])])


@register('is_connected', 'graphs', 'is_connected(G)',
          'true if every vertex can reach every other',
          'is_connected([[1, 2], [3, 4]])', 'false')
def f_is_connected(G):
    return len(_components(_graph(G))) <= 1


@register('components', 'graphs', 'components(G)', 'connected components',
          'components([[1, 2], [3, 4], [4, 5]])', '[[1, 2], [3, 4, 5]]')
def f_components(G):
    return _components(_graph(G))


@register('is_bipartite', 'graphs', 'is_bipartite(G)', 'true if the vertices split into two '
          'independent sets', 'is_bipartite([[1, 2], [2, 3], [3, 4], [4, 1]])', 'true')
def f_is_bipartite(G):
    adj = _graph(G)
    color = {}
    for s in _sorted_vertices(adj):
        if s in color:
            continue
        color[s] = 0
        stack = [s]
        while stack:
            u = stack.pop()
            for v in adj[u]:
                if v not in color:
                    color[v] = 1 - color[u]
                    stack.append(v)
                elif color[v] == color[u]:
                    return False
    return True


@register('is_tree', 'graphs', 'is_tree(G)', 'true if connected without cycles',
          'is_tree([[1, 2], [1, 3], [3, 4]])', 'true')
def f_is_tree(G):
    adj = _graph(G)
    edges = sum(len(n) for n in adj.values()) // 2
    return len(_components(adj)) == 1 and edges == len(adj) - 1


@register('mst', 'graphs', 'mst(G)', 'minimum spanning tree (Kruskal): weight and edges',
          'mst([[1, 2, 4], [2, 3, 1], [1, 3, 2], [3, 4, 5]])',
          'weight = 8, edges = [[2, 3], [1, 3], [3, 4]]')
def f_mst(G):
    adj = _graph(G, weighted=True)
    parent = {v: v for v in adj}

    def find(v):
        while parent[v] != v:
            parent[v] = parent[parent[v]]
            v = parent[v]
        return v

    edges = sorted({(w, sp.default_sort_key(u), sp.default_sort_key(v), u, v)
                    for u in adj for v, w in adj[u].items()
                    if sp.default_sort_key(u) < sp.default_sort_key(v)},
                   key=lambda e: (float(e[0]), e[1], e[2]))
    total, chosen = sp.Integer(0), []
    for w, _, _, u, v in edges:
        ru, rv = find(u), find(v)
        if ru != rv:
            parent[ru] = rv
            total += w
            chosen.append([u, v])
    return Labeled([('weight', total), ('edges', chosen)])


@register('walks', 'graphs', 'walks(G, a, b, k)', 'number of walks of length k from a to b',
          'walks([[1, 2], [2, 3], [3, 1]], 1, 1, 3)', '2')
def f_walks(G, a, b, k):
    adj = _graph(G)
    vs = _sorted_vertices(adj)
    a, b = _unwrap(a), _unwrap(b)
    if a not in adj or b not in adj:
        raise CalcError('both vertices must be in the graph')
    A = f_adjacency(G)
    return (A ** _int(k, 'k', 0, 10_000))[vs.index(a), vs.index(b)]


@register('euler_path', 'graphs', 'euler_path(G)',
          'path using every edge once (circuit if it returns), or false',
          'euler_path([[1, 2], [2, 3], [3, 1], [3, 4]])', '[3, 1, 2, 3, 4]')
def f_euler_path(G):
    adj = _graph(G)
    graph = {u: dict.fromkeys(adj[u], 0) for u in adj}
    multi = {}
    for e in _seq(G, 'edge list', 20_000):
        e = _unwrap(e)
        if len(e) >= 2:
            key = frozenset((e[0], e[1]))
            multi[key] = multi.get(key, 0) + 1
    for key, count in multi.items():
        pair = list(key)
        u, v = (pair[0], pair[0]) if len(pair) == 1 else (pair[0], pair[1])
        graph[u][v] = count
        graph[v][u] = count
    degree = {u: sum(c * (2 if v == u else 1) for v, c in graph[u].items()) for u in graph}
    with_edges = [u for u in graph if degree[u] > 0]
    if not with_edges:
        return False
    sub = {u: {v: 1 for v in graph[u]} for u in with_edges}
    if len(_components(sub)) != 1:
        return False
    odd = sorted((u for u in with_edges if degree[u] % 2), key=sp.default_sort_key)
    if len(odd) not in (0, 2):
        return False
    start = odd[0] if odd else sorted(with_edges, key=sp.default_sort_key)[0]
    stack, path = [start], []
    while stack:
        u = stack[-1]
        nxt = next((v for v in sorted(graph[u], key=sp.default_sort_key) if graph[u][v] > 0), None)
        if nxt is None:
            path.append(stack.pop())
        else:
            graph[u][nxt] -= 1
            if nxt != u:
                graph[nxt][u] -= 1
            stack.append(nxt)
    return path[::-1]


@register('density', 'graphs', 'density(G)', 'edges / possible edges',
          'density([[1, 2], [2, 3], [3, 1], [3, 4]])', '2/3 ≈ 0.666666666666667')
def f_density(G):
    adj = _graph(G)
    n = len(adj)
    if n < 2:
        raise CalcError('density needs at least 2 vertices')
    edges = sum(1 for u in adj for v in adj[u] if u != v) // 2
    return sp.Rational(2 * edges, n * (n - 1))


@register('clustering', 'graphs', 'clustering(G, v=all)',
          'clustering coefficient of v, or the average over all vertices',
          'clustering([[1, 2], [2, 3], [3, 1], [3, 4]], 3)', '1/3 ≈ 0.333333333333333')
def f_clustering(G, v=None):
    adj = _graph(G)

    def local(u):
        nb = [w for w in adj[u] if w != u]
        k = len(nb)
        if k < 2:
            return sp.Integer(0)
        links = sum(1 for i in range(k) for j in range(i + 1, k) if nb[j] in adj[nb[i]])
        return sp.Rational(2 * links, k * (k - 1))

    if v is not None:
        v = _unwrap(v)
        if v not in adj:
            raise CalcError('vertex is not in the graph')
        return local(v)
    return sp.Add(*[local(u) for u in adj]) / len(adj)


@register('chromatic_number', 'graphs', 'chromatic_number(G)',
          'fewest colors so that neighbors differ (at most 30 vertices)',
          'chromatic_number([[1, 2], [2, 3], [3, 1], [3, 4]])', '3')
def f_chromatic_number(G):
    adj = _graph(G)
    vs = sorted(adj, key=lambda v: -len(adj[v]))
    if len(vs) > 30:
        raise CalcError('at most 30 vertices')
    if any(v in adj[v] for v in vs):
        raise CalcError('a vertex with a loop cannot be colored')
    if not vs:
        return 0

    def colorable(k):
        colors = {}

        def place(i):
            if i == len(vs):
                return True
            v = vs[i]
            used = {colors[u] for u in adj[v] if u in colors}
            for c in range(k):
                if c not in used:
                    colors[v] = c
                    if place(i + 1):
                        return True
                    del colors[v]
            return False

        return place(0)

    for k in range(1, len(vs) + 1):
        if colorable(k):
            return k
    return len(vs)


# --- order theory and relations -----------------------------------------------------------

def _relation(R):
    pairs = []
    for p in _seq(R, 'relation', 10_000):
        p = _unwrap(p)
        if not isinstance(p, (list, tuple)) or len(p) != 2:
            raise CalcError('a relation is a list of pairs such as [[1, 2], [2, 3]]')
        pairs.append((p[0], p[1]))
    return set(pairs)


@register('relation_props', 'order', 'relation_props(R, S=field of R)',
          'properties of a relation given as pairs: reflexive, symmetric, antisymmetric, '
          'transitive, partial/total order, equivalence',
          'relation_props([[1, 1], [2, 2], [1, 2]])',
          'reflexive = true, symmetric = false, antisymmetric = true, transitive = true, '
          'partial_order = true, total_order = true, equivalence = false')
def f_relation_props(R, S=None):
    rel = _relation(R)
    base = set(_seq(S, 'set')) if S is not None else {x for p in rel for x in p}
    if len(base) > 1000:
        raise CalcError('set has more than 1000 elements')
    reflexive = all((x, x) in rel for x in base)
    symmetric = all((b, a) in rel for a, b in rel)
    antisymmetric = all(a == b or (b, a) not in rel for a, b in rel)
    transitive = all((a, d) in rel for a, b in rel for c, d in rel if b == c)
    partial = reflexive and antisymmetric and transitive
    total = partial and all((a, b) in rel or (b, a) in rel for a in base for b in base)
    return Labeled([('reflexive', reflexive), ('symmetric', symmetric),
                    ('antisymmetric', antisymmetric), ('transitive', transitive),
                    ('partial_order', partial), ('total_order', total),
                    ('equivalence', reflexive and symmetric and transitive)])


@register('transitive_closure', 'order', 'transitive_closure(R)',
          'smallest transitive relation containing R (Warshall)',
          'transitive_closure([[1, 2], [2, 3]])', '[(1, 2), (1, 3), (2, 3)]')
def f_transitive_closure(R):
    rel = _relation(R)
    elems = sorted({x for p in rel for x in p}, key=sp.default_sort_key)
    if len(elems) > 300:
        raise CalcError('at most 300 elements')
    reach = {a: {b for (x, b) in rel if x == a} for a in elems}
    for k in elems:
        for i in elems:
            if k in reach[i]:
                reach[i] |= reach[k]
    return sorted(((a, b) for a in elems for b in reach[a]),
                  key=lambda p: (sp.default_sort_key(p[0]), sp.default_sort_key(p[1])))


@register('hasse', 'order', 'hasse(R)', 'cover pairs of a partial order (edges of its '
          'Hasse diagram)', 'hasse([[1, 2], [2, 4], [1, 4], [1, 1], [2, 2], [4, 4]])',
          '[(1, 2), (2, 4)]')
def f_hasse(R):
    rel = {(a, b) for a, b in _relation(R) if a != b}
    covers = [(a, b) for a, b in rel
              if not any((a, c) in rel and (c, b) in rel for c in {x for p in rel for x in p})]
    return sorted(covers, key=lambda p: (sp.default_sort_key(p[0]), sp.default_sort_key(p[1])))

# --- 3. Analysis: calculus ------------------------------------------------------------

def _diff_spec(f, spec):
    """diff(f), diff(f, x), diff(f, x, 2), diff(f, x, y)."""
    if not spec:
        return [_free_var(f)]
    out = []
    for s in spec:
        s = _unwrap(s)
        if isinstance(s, sp.Symbol):
            out.append(s)
        elif isinstance(s, sp.Basic) and s.is_Integer:
            if not out:
                raise CalcError('name the variable before the order, e.g. diff(f, x, 2)')
            n = _int(s, 'order', 0, 1000)
            out[-1] = (out[-1] if isinstance(out[-1], sp.Symbol) else out[-1][0], n)
        else:
            raise CalcError('diff: variables and orders expected, e.g. diff(f, x, 2)')
    return out


@register('diff', 'calculus', 'diff(f, x) / diff(f, x, n) / diff(f, x, y)',
          'derivative (n-th, or partial in several variables)', 'diff(x^3 + sin(x), x)',
          '3*x^2 + cos(x)', aliases=('derivative',))
def f_diff(f, *spec):
    f = _unwrap(f)
    if isinstance(f, (list, tuple)):
        f = _matrix(f)
    if not isinstance(f, sp.MatrixBase):
        f = _expr(f, 'f')
    spec = _diff_spec(f if not isinstance(f, sp.MatrixBase) else sp.Add(*f), spec)
    return sp.diff(f, *spec)


def _integral_limits(f, spec):
    """integrate(f, x), integrate(f, x, y) (all variables: indefinite), or groups of
    three (x, a, b) for definite integrals."""
    if not spec:
        return [_free_var(f)]
    spec = [_unwrap(s) for s in spec]
    if all(isinstance(s, sp.Symbol) for s in spec) and len(spec) % 3 != 0:
        return spec
    if len(spec) % 3 != 0:
        raise CalcError('integrate: write integrate(f, x) or integrate(f, x, a, b)')
    limits = []
    for i in range(0, len(spec), 3):
        v = spec[i]
        if not isinstance(v, sp.Symbol):
            raise CalcError('integrate: write integrate(f, x) or integrate(f, x, a, b)')
        limits.append((v, _expr(spec[i + 1], 'lower limit'), _expr(spec[i + 2], 'upper limit')))
    return limits


@register('integrate', 'calculus', 'integrate(f, x) / integrate(f, x, a, b) / '
          'integrate(f, x, a, b, y, c, d)', 'antiderivative, definite or multiple integral',
          'integrate(x^2, x, 0, 3)', '9', aliases=('integral',))
def f_integrate(f, *spec):
    f = _expr(f, 'f')
    result = sp.integrate(f, *_integral_limits(f, spec))
    return result


@register('nintegrate', 'calculus', 'nintegrate(f, x, a, b)', 'numeric definite integral',
          'nintegrate(exp(-x^2), x, 0, 1)', '0.746824132812427')
def f_nintegrate(f, x, a, b):
    f = _expr(f, 'f')
    value = sp.Integral(f, (_symbol(x), _expr(a, 'a'), _expr(b, 'b'))).evalf(STATE.precision)
    if not value.is_number:
        raise CalcError('nintegrate needs a function of x only')
    return value


@register('limit', 'calculus', 'limit(f, x, a)', 'two-sided limit (zoo if it does not exist)',
          'limit(sin(x)/x, x, 0)', '1')
def f_limit(f, x, a):
    f, x, a = _expr(f, 'f'), _symbol(x), _expr(a, 'a')
    if a in (sp.oo, -sp.oo):
        return sp.limit(f, x, a)
    left, right = sp.limit(f, x, a, '-'), sp.limit(f, x, a, '+')
    if left != right:
        raise CalcError(f'the limit does not exist: from the left {sstr(left)}, '
                        f'from the right {sstr(right)}')
    return right


@register('limit_left', 'calculus', 'limit_left(f, x, a)', 'limit as x -> a from below',
          'limit_left(1/x, x, 0)', '-oo')
def f_limit_left(f, x, a):
    return sp.limit(_expr(f, 'f'), _symbol(x), _expr(a, 'a'), '-')


@register('limit_right', 'calculus', 'limit_right(f, x, a)', 'limit as x -> a from above',
          'limit_right(1/x, x, 0)', 'oo')
def f_limit_right(f, x, a):
    return sp.limit(_expr(f, 'f'), _symbol(x), _expr(a, 'a'), '+')


@register('series', 'calculus', 'series(f, x, a=0, n=6)', 'Taylor series with remainder term',
          'series(exp(x), x, 0, 4)', '1 + x + x^2/2 + x^3/6 + O(x^4)')
def f_series(f, x=None, a=0, n=6):
    f = _expr(f, 'f')
    x = _symbol(x) if x is not None else _free_var(f)
    return sp.series(f, x, _expr(a, 'a'), _int(n, 'n', 1, 200))


@register('taylor', 'calculus', 'taylor(f, x, a=0, n=6)', 'Taylor polynomial of degree < n',
          'taylor(cos(x), x, 0, 5)', 'x^4/24 - x^2/2 + 1')
def f_taylor(f, x=None, a=0, n=6):
    return f_series(f, x, a, n).removeO()


@register('summation', 'calculus', 'summation(f, n, a, b)', 'sum of f for n = a..b',
          'summation(k, k, 1, n)', 'n^2/2 + n/2')
def f_summation(f, n, a, b):
    return sp.summation(_expr(f, 'f'), (_symbol(n), _expr(a, 'a'), _expr(b, 'b')))


@register('singularities', 'calculus', 'singularities(f, x)', 'points where f is singular',
          'singularities(1/(x^2 - 1), x)', '{-1, 1}')
def f_singularities(f, x=None):
    f = _expr(f, 'f')
    return sp.singularities(f, _symbol(x) if x is not None else _free_var(f))


@register('is_continuous', 'calculus', 'is_continuous(f, x, a)', 'true if f is continuous at a',
          'is_continuous(abs(x), x, 0)', 'true')
def f_is_continuous(f, x, a):
    from sympy.calculus.util import continuous_domain
    f, x, a = _expr(f, 'f'), _symbol(x), _real(a, 'a')
    r = continuous_domain(f, x, sp.S.Reals).contains(a)
    if r not in (sp.true, sp.false):
        raise CalcError('could not decide')
    return r


# --- complex analysis ----------------------------------------------------------------------

sympy_function('re', 're', 'complex', 're(z)', 'real part', 're((2 + 3I)^2)', '-5')
sympy_function('im', 'im', 'complex', 'im(z)', 'imaginary part', 'im((2 + 3I)^2)', '12')
sympy_function('conj', 'conjugate', 'complex', 'conj(z)', 'complex conjugate', 'conj(3 - 4I)',
               '3 + 4*I', aliases=('conjugate',))
sympy_function('arg', 'arg', 'complex', 'arg(z)', 'argument (angle) in radians', 'arg(1 + I)',
               'pi/4 ≈ 0.785398163397448')
sympy_function('expand_complex', 'expand_complex', 'complex', 'expand_complex(z)',
               'write as a + b*I', 'expand_complex(exp(I pi/3))',
               '1/2 + sqrt(3)*I/2 ≈ 0.5 + 0.866025403784439*I')


@register('polar', 'complex', 'polar(z)', 'polar form (r, angle)', 'polar(1 + I)',
          '(sqrt(2), pi/4) ≈ (1.4142135623731, 0.785398163397448)')
def f_polar(z):
    z = _number(z, 'z')
    return (sp.Abs(z), sp.arg(z))


@register('rect', 'complex', 'rect(r, angle)', 'from polar form to a + b*I', 'rect(2, pi/3)',
          '1 + sqrt(3)*I ≈ 1.0 + 1.73205080756888*I')
def f_rect(r, theta):
    return sp.expand_complex(_expr(r, 'r') * sp.exp(sp.I * _expr(theta, 'angle')))


@register('residue', 'complex', 'residue(f, z, a)', 'residue of f at z = a',
          'residue(1/(z^2 + 1), z, I)', '-I/2 = -0.5*I')
def f_residue(f, z, a):
    return sp.residue(_expr(f, 'f'), _symbol(z), _expr(a, 'a'))


@register('roots_of_unity', 'complex', 'roots_of_unity(n)', 'the n complex n-th roots of 1',
          'roots_of_unity(4)', '[1, I, -1, -I]')
def f_roots_of_unity(n):
    n = _int(n, 'n', 1, 1000)
    return [sp.exp(2 * sp.pi * sp.I * k / n) for k in range(n)]


# --- Fourier and harmonic analysis, transforms ------------------------------------------------

@register('fourier_series', 'fourier', 'fourier_series(f, x, a, b, n=5)',
          'Fourier series of f on a..b, first n terms', 'fourier_series(x, x, -pi, pi, 3)',
          '2*sin(x) - sin(2*x) + 2*sin(3*x)/3')
def f_fourier_series(f, x, a, b, n=5):
    s = sp.fourier_series(_expr(f, 'f'), (_symbol(x), _expr(a, 'a'), _expr(b, 'b')))
    return s.truncate(_int(n, 'n', 1, 100))


@register('fourier', 'fourier', 'fourier(f, x, k)',
          'Fourier transform, convention integral f(x) e^(-2 pi i x k) dx',
          'fourier(exp(-x^2), x, k)', 'sqrt(pi)*exp(-pi^2*k^2)')
def f_fourier(f, x, k):
    return sp.fourier_transform(_expr(f, 'f'), _symbol(x), _symbol(k, 'k'))


@register('ifourier', 'fourier', 'ifourier(F, k, x)', 'inverse Fourier transform',
          'ifourier(sqrt(pi) exp(-pi^2 k^2), k, x)', 'exp(-x^2)')
def f_ifourier(F, k, x):
    return sp.inverse_fourier_transform(_expr(F, 'F'), _symbol(k, 'k'), _symbol(x))


@register('laplace', 'fourier', 'laplace(f, t, s)', 'Laplace transform', 'laplace(t^2, t, s)',
          '2/s^3')
def f_laplace(f, t, s):
    return sp.laplace_transform(_expr(f, 'f'), _symbol(t), _symbol(s), noconds=True)


@register('ilaplace', 'fourier', 'ilaplace(F, s, t)', 'inverse Laplace transform '
          '(Heaviside(t) = 1 for t > 0)', 'ilaplace(1/(s + 2), s, t)', 'exp(-2*t)*Heaviside(t)')
def f_ilaplace(F, s, t):
    return sp.inverse_laplace_transform(_expr(F, 'F'), _symbol(s), _symbol(t))


def _dft(data, sign):
    xs = _numbers(data, 'data')
    n = len(xs)
    if n > 4096:
        raise CalcError('at most 4096 values')
    exact = n <= 16 and all(not x.has(sp.Float) for x in xs)
    if exact:
        out = []
        for k in range(n):
            s = sp.Add(*[x * sp.exp(sign * 2 * sp.pi * sp.I * k * j / n)
                         for j, x in enumerate(xs)])
            out.append(sp.nsimplify(sp.expand_complex(s)) if s.is_number else s)
        return out
    with mpmath.workdps(STATE.precision + 5):
        vals = [mpmath.mpc(complex(sp.N(x, STATE.precision + 5))) for x in xs]
        out = []
        for k in range(n):
            s = mpmath.fsum(v * mpmath.expjpi(sign * 2 * k * j / mpmath.mpf(n))
                            for j, v in enumerate(vals))
            out.append(sp.Float(s.real, STATE.precision)
                       + sp.Float(s.imag, STATE.precision) * sp.I)
        return out


@register('dft', 'fourier', 'dft(data)',
          'discrete Fourier transform X_k = sum x_j e^(-2 pi i jk/n)',
          'dft([1, 2, 3, 4])', '[10, -2 + 2*I, -2, -2 - 2*I]')
def f_dft(data):
    return _dft(data, -1)


@register('idft', 'fourier', 'idft(X)', 'inverse discrete Fourier transform',
          'idft([10, -2 + 2I, -2, -2 - 2I])', '[1, 2, 3, 4]')
def f_idft(data):
    n = len(_seq(data, 'data'))
    return [sp.nsimplify(v / n) if v.is_number and not v.has(sp.Float) else v / n
            for v in _dft(data, 1)]


@register('inner', 'fourier', 'inner(f, g, x, a, b)',
          'inner product of functions: integral of f*conj(g) over a..b',
          'inner(sin(x), sin(2x), x, -pi, pi)', '0')
def f_inner(f, g, x, a, b):
    x = _symbol(x)
    return sp.integrate(_expr(f, 'f') * sp.conjugate(_expr(g, 'g')),
                        (x, _expr(a, 'a'), _expr(b, 'b')))


@register('l2norm', 'fourier', 'l2norm(f, x, a, b)', 'L2 norm sqrt(integral |f|^2 dx)',
          'l2norm(x, x, 0, 3)', '3')
def f_l2norm(f, x, a, b):
    x = _symbol(x)
    f = _expr(f, 'f')
    return sp.sqrt(sp.integrate(f * sp.conjugate(f), (x, _expr(a, 'a'), _expr(b, 'b'))))


# --- vector and multivariable calculus --------------------------------------------------------

def _field(F, n=None, what='vector field'):
    comps = [_expr(c, what) for c in _seq(F, what)]
    if n is not None and len(comps) != n:
        raise CalcError(f'{what} needs {n} components')
    return comps


@register('grad', 'vector', 'grad(f, [x, y, ...])', 'gradient', 'grad(x^2 y, [x, y])',
          '[2*x*y, x^2]', aliases=('gradient',))
def f_grad(f, variables):
    f = _expr(f, 'f')
    return sp.ImmutableMatrix([sp.diff(f, v) for v in _symbols(variables)])


@register('divergence', 'vector', 'divergence(F, [x, y, ...])', 'divergence of a vector field',
          'divergence([x^2, y^2, z^2], [x, y, z])', '2*x + 2*y + 2*z')
def f_divergence(F, variables):
    vs = _symbols(variables)
    comps = _field(F, len(vs))
    return sp.Add(*[sp.diff(c, v) for c, v in zip(comps, vs)])


@register('curl', 'vector', 'curl(F, [x, y, z])', 'curl of a 3D vector field',
          'curl([-y, x, 0], [x, y, z])', '[0, 0, 2]')
def f_curl(F, variables):
    x, y, z = _symbols(variables) if len(_symbols(variables)) == 3 else (None,) * 3
    if x is None:
        raise CalcError('curl needs three variables')
    P, Q, R = _field(F, 3)
    return sp.ImmutableMatrix([sp.diff(R, y) - sp.diff(Q, z), sp.diff(P, z) - sp.diff(R, x),
                               sp.diff(Q, x) - sp.diff(P, y)])


@register('laplacian', 'vector', 'laplacian(f, [x, y, ...])', 'sum of second derivatives',
          'laplacian(x^2 + y^2, [x, y])', '4')
def f_laplacian(f, variables):
    f = _expr(f, 'f')
    return sp.Add(*[sp.diff(f, v, 2) for v in _symbols(variables)])


@register('jacobian', 'vector', 'jacobian(F, [x, y, ...])', 'Jacobian matrix',
          'jacobian([x y, x + y], [x, y])', '[[y, x], [1, 1]]')
def f_jacobian(F, variables):
    return sp.ImmutableMatrix(_field(F, what='functions')).jacobian(_symbols(variables))


@register('hessian', 'vector', 'hessian(f, [x, y, ...])', 'Hessian matrix of second derivatives',
          'hessian(x^2 y, [x, y])', '[[2*y, 2*x], [2*x, 0]]')
def f_hessian(f, variables):
    return sp.ImmutableMatrix(sp.hessian(_expr(f, 'f'), _symbols(variables)))


@register('line_integral', 'vector', 'line_integral(F, [x, y], [x(t), y(t)], t, a, b)',
          'work integral of the field F along the curve r(t), t = a..b',
          'line_integral([-y, x], [x, y], [cos(t), sin(t)], t, 0, 2pi)',
          '2*pi ≈ 6.28318530717959')
def f_line_integral(F, variables, curve, t, a, b):
    vs = _symbols(variables)
    comps = _field(F, len(vs))
    r = _field(curve, len(vs), 'curve')
    t = _symbol(t)
    sub = dict(zip(vs, r))
    integrand = sp.Add(*[c.subs(sub, simultaneous=True) * sp.diff(ri, t)
                         for c, ri in zip(comps, r)])
    return sp.integrate(sp.simplify(integrand), (t, _expr(a, 'a'), _expr(b, 'b')))


def _classify_point(H, f, point):
    Hp = H.subs(point)
    if Hp.shape == (1, 1):
        v = Hp[0, 0]
        if v.is_positive:
            return 'local minimum'
        if v.is_negative:
            return 'local maximum'
        return 'inconclusive'
    if Hp.is_positive_definite:
        return 'local minimum'
    if Hp.is_negative_definite:
        return 'local maximum'
    eig = [e for e in Hp.eigenvals()]
    if any(e.is_positive for e in eig) and any(e.is_negative for e in eig):
        return 'saddle point'
    return 'inconclusive'


@register('critical_points', 'vector', 'critical_points(f, x) / critical_points(f, [x, y])',
          'points where the gradient is 0, classified with the second derivative test',
          'critical_points(x^3 - 3x, x)',
          'x = -1: local maximum, f = 2\nx = 1: local minimum, f = -2')
def f_critical_points(f, variables=None):
    f = _expr(f, 'f')
    vs = _symbols(variables) if variables is not None else [_free_var(f)]
    grad = [sp.diff(f, v) for v in vs]
    sols = sp.solve(grad, vs, dict=True)
    if not sols:
        return Text('no critical points')
    H = sp.hessian(f, vs)
    lines = []
    fmt = Formatter(STATE, False)
    for s in sols:
        if any(not v.is_real for v in s.values() if v.is_number):
            continue
        point = ', '.join(f'{sstr(v)} = {fmt.one(s.get(v, v))}' for v in vs)
        kind = _classify_point(H, f, s)
        lines.append(f'{point}: {kind}, f = {fmt.one(sp.simplify(f.subs(s)))}')
    if not lines:
        return Text('no real critical points')
    return Text('\n'.join(sorted(lines, key=_natural_key)))


def _natural_key(text):
    m = re.search(r'= (-?[\d.]+)', text)
    try:
        return (0, float(m.group(1))) if m else (1, text)
    except ValueError:
        return (1, text)


# --- differential equations and calculus of variations -----------------------------------------

@register('dsolve', 'ode', "dsolve(eq, y(x), {y(0): 1})",
          "solve an ordinary differential equation (or write y'' + y = 0 directly)",
          "dsolve(diff(y(x), x) == 2y(x), y(x))", 'y(x) = C1*exp(2*x)')
def f_dsolve(eq, f=None, ics=None):
    eq = _unwrap(eq)
    if not isinstance(eq, (sp.Equality, sp.Expr)):
        raise CalcError('dsolve needs a differential equation')
    ics = _unwrap(ics)
    if ics is not None and not isinstance(ics, dict):
        raise CalcError('initial conditions must be a dict such as {y(0): 1}')
    f = _unwrap(f)
    kwargs = {'ics': ics} if ics else {}
    return sp.dsolve(eq, f, **kwargs) if f is not None else sp.dsolve(eq, **kwargs)


@register('pdsolve', 'ode', 'pdsolve(eq, u(x, y))', 'solve a first-order linear partial '
          'differential equation', 'pdsolve(diff(u(x, y), x) + diff(u(x, y), y), u(x, y))',
          'u(x, y) = F(x - y)')
def f_pdsolve(eq, f=None):
    eq = _unwrap(eq)
    return sp.pdsolve(eq, _unwrap(f)) if f is not None else sp.pdsolve(eq)


@register('rsolve', 'ode', 'rsolve(eq, a(n), {a(0): 1})',
          'solve a recurrence relation (difference equation)',
          'rsolve(a(n + 1) - 2a(n), a(n), {a(0): 3})', '3*2^n')
def f_rsolve(eq, f, ics=None):
    ics = _unwrap(ics)
    if ics is not None and not isinstance(ics, dict):
        raise CalcError('initial values must be a dict such as {a(0): 1}')
    result = sp.rsolve(_expr(eq, 'recurrence'), _unwrap(f), ics) if ics else \
        sp.rsolve(_expr(eq, 'recurrence'), _unwrap(f))
    if result is None:
        raise CalcError('could not solve the recurrence')
    return result


@register('euler_lagrange', 'ode', 'euler_lagrange(L, y(x), x)',
          'Euler-Lagrange equation of the functional with integrand L (calculus of variations)',
          'euler_lagrange(diff(y(x), x)^2/2 - y(x)^2/2, y(x), x)',
          '[-y(x) - Derivative(y(x), (x, 2)) = 0]')
def f_euler_lagrange(L, f, x):
    from sympy.calculus.euler import euler_equations
    return euler_equations(_expr(L, 'L'), _unwrap(f), _symbol(x))


def _ode_step_func(f, x, y):
    f, x, y = _expr(f, 'f'), _symbol(x), _symbol(y, 'y')

    def F(xv, yv):
        v = f.evalf(STATE.precision + 5, subs={x: xv, y: yv})
        if not v.is_number:
            raise CalcError('f may only contain x and y')
        return v
    return F


@register('ode_euler', 'numerical', 'ode_euler(f, x, y, x0, y0, h, n)',
          "Euler's method for y' = f(x, y): y after n steps of size h",
          'ode_euler(y, x, y, 0, 1, 0.1, 10)', '2.5937424601')
def f_ode_euler(f, x, y, x0, y0, h, n):
    F = _ode_step_func(f, x, y)
    xv, yv, h = _real(x0, 'x0'), _real(y0, 'y0'), _real(h, 'h')
    for _ in range(_int(n, 'n', 1, MAX_ITERATIONS)):
        yv = yv + h * F(xv, yv)
        xv = xv + h
    return sp.N(yv, STATE.precision)


@register('ode_rk4', 'numerical', 'ode_rk4(f, x, y, x0, y0, h, n)',
          "classical Runge-Kutta (RK4) for y' = f(x, y): y after n steps",
          'ode_rk4(y, x, y, 0, 1, 0.1, 10)', '2.71827974413517')
def f_ode_rk4(f, x, y, x0, y0, h, n):
    F = _ode_step_func(f, x, y)
    xv, yv, h = _real(x0, 'x0'), _real(y0, 'y0'), _real(h, 'h')
    for _ in range(_int(n, 'n', 1, MAX_ITERATIONS)):
        k1 = F(xv, yv)
        k2 = F(xv + h / 2, yv + h * k1 / 2)
        k3 = F(xv + h / 2, yv + h * k2 / 2)
        k4 = F(xv + h, yv + h * k3)
        yv = yv + h * (k1 + 2 * k2 + 2 * k3 + k4) / 6
        xv = xv + h
    return sp.N(yv, STATE.precision)


# --- dynamical systems and chaos ----------------------------------------------------------------

def _iterate_values(f, x, x0, n):
    f, x = _expr(f, 'f'), _symbol(x)
    n = _int(n, 'n', 0, 10_000)
    v = sp.N(_number(x0, 'x0'), STATE.precision + 5)
    out = [v]
    for _ in range(n):
        v = f.evalf(STATE.precision + 5, subs={x: v})
        if not v.is_number:
            raise CalcError('f may only contain the variable x')
        out.append(v)
    return out


@register('iterate', 'dynamics', 'iterate(f, x, x0, n)', 'x0, f(x0), f(f(x0)), ... (n steps)',
          'iterate(x/2 + 1, x, 0, 4)', '[0, 1.0, 1.5, 1.75, 1.875]')
def f_iterate(f, x, x0, n):
    return [sp.Float(v, STATE.precision) if v != 0 else sp.Integer(0)
            for v in _iterate_values(f, x, x0, n)]


@register('fixed_points', 'dynamics', 'fixed_points(f, x)', 'solutions of f(x) = x',
          'fixed_points(x^2 - 2, x)', '[-1, 2]')
def f_fixed_points(f, x):
    x = _symbol(x)
    return sp.solve(_expr(f, 'f') - x, x)


@register('logistic_map', 'dynamics', 'logistic_map(r, x0, n)',
          'iterate x -> r*x*(1 - x) n times (chaotic for r near 4)', 'logistic_map(2, 0.1, 3)',
          '[0.1, 0.18, 0.2952, 0.41611392]')
def f_logistic_map(r, x0, n):
    x = sp.Dummy('x')
    vals = _iterate_values(_real(r, 'r') * x * (1 - x), x, x0, n)
    return [sp.Float(v, STATE.precision) for v in vals]


@register('lyapunov', 'dynamics', 'lyapunov(f, x, x0, n=1000)',
          'Lyapunov exponent of the map x -> f(x) (positive means chaos)',
          'lyapunov(4x(1 - x), x, 0.3, 2000)', None)
def f_lyapunov(f, x, x0, n=1000):
    f, x = _expr(f, 'f'), _symbol(x)
    df = sp.diff(f, x)
    n = _int(n, 'n', 1, 100_000)
    v = sp.N(_number(x0, 'x0'), 30)
    total = mpmath.mpf(0)
    for _ in range(n):
        d = df.evalf(30, subs={x: v})
        if d == 0:
            raise CalcError('derivative is 0 on the orbit')
        total += mpmath.log(abs(mpmath.mpf(sp.Float(d, 30)._mpf_)))
        v = f.evalf(30, subs={x: v})
    return sp.Float(total / n, STATE.precision)


@register('equilibria', 'dynamics', "equilibria([f, g], [x, y])",
          "equilibrium points of x' = f, y' = g with stability from the Jacobian eigenvalues",
          'equilibria([y, -x - y], [x, y])', 'x = 0, y = 0: stable (attracting)')
def f_equilibria(F, variables):
    vs = _symbols(variables)
    comps = _field(F, len(vs), 'system')
    sols = sp.solve(comps, vs, dict=True)
    if not sols:
        return Text('no equilibrium points')
    J = sp.Matrix(comps).jacobian(vs)
    fmt = Formatter(STATE, False)
    lines = []
    for s in sols:
        eig = list(J.subs(s).eigenvals())
        res = [sp.re(sp.N(e)) for e in eig]
        if all(r < 0 for r in res):
            kind = 'stable (attracting)'
        elif any(r > 0 for r in res) and any(r < 0 for r in res):
            kind = 'saddle (unstable)'
        elif any(r > 0 for r in res):
            kind = 'unstable (repelling)'
        else:
            kind = 'inconclusive (center or degenerate)'
        point = ', '.join(f'{sstr(v)} = {fmt.one(s.get(v, v))}' for v in vs)
        lines.append(f'{point}: {kind}')
    return Text('\n'.join(lines))


# --- 4. Geometry: analytic and computational --------------------------------------------------

@register('distance', 'analytic_geometry', 'distance(P, Q)',
          'distance between points (or numbers)',
          'distance([1, 2], [4, 6])', '5')
def f_distance(P, Q):
    P, Q = _unwrap(P), _unwrap(Q)
    if isinstance(P, sp.Expr) and isinstance(Q, sp.Expr):
        return sp.Abs(P - Q)
    p, q = _point(P, 'P'), _point(Q, 'Q')
    if len(p) != len(q):
        raise CalcError('points must have the same dimension')
    return sp.sqrt(sp.Add(*[(a - b) ** 2 for a, b in zip(p, q)]))


@register('midpoint', 'analytic_geometry', 'midpoint(P, Q)', 'midpoint of a segment',
          'midpoint([1, 2], [5, 8])', '[3, 5]')
def f_midpoint(P, Q):
    p, q = _point(P, 'P'), _point(Q, 'Q')
    if len(p) != len(q):
        raise CalcError('points must have the same dimension')
    return [(a + b) / 2 for a, b in zip(p, q)]


@register('line', 'analytic_geometry', 'line(P, Q)', 'equation of the line through P and Q',
          'line([0, 1], [2, 5])', 'y = 2*x + 1')
def f_line(P, Q):
    (x1, y1), (x2, y2) = _point(P, 'P')[:2], _point(Q, 'Q')[:2]
    x, y = sp.Symbol('x'), sp.Symbol('y')
    if sp.simplify(x2 - x1) == 0:
        if sp.simplify(y2 - y1) == 0:
            raise CalcError('the points are equal')
        return sp.Eq(x, x1)
    k = sp.simplify((y2 - y1) / (x2 - x1))
    return sp.Eq(y, sp.expand(k * (x - x1) + y1))


@register('circle', 'analytic_geometry', 'circle(C, r)', 'equation of the circle with centre C',
          'circle([1, -2], 3)', '(x - 1)^2 + (y + 2)^2 = 9')
def f_circle(C, r):
    a, b = _point(C, 'centre')[:2]
    x, y = sp.Symbol('x'), sp.Symbol('y')
    return sp.Eq((x - a) ** 2 + (y - b) ** 2, _expr(r, 'r') ** 2)


@register('angle', 'analytic_geometry', 'angle(u, v)', 'angle between vectors in radians',
          'deg(angle([1, 0], [1, 1]))', '45')
def f_angle(u, v):
    u, v = _vector(u, 'u'), _vector(v, 'v')
    if u.shape != v.shape:
        raise CalcError('vectors must have the same dimension')
    nu, nv = u.norm(), v.norm()
    if nu.is_zero or nv.is_zero:
        raise CalcError('the angle with a zero vector is undefined')
    return sp.acos(sp.simplify(u.dot(v) / (nu * nv)))


def _polygon(points, minimum=3):
    pts = [_point(p, 'vertex')[:2] for p in _seq(points, 'points', 100_000)]
    if len(pts) < minimum:
        raise CalcError(f'needs at least {minimum} points')
    return pts


@register('area_polygon', 'analytic_geometry', 'area_polygon([P1, P2, ...])',
          'area of a polygon from its vertices in order (shoelace formula)',
          'area_polygon([[0, 0], [4, 0], [4, 3]])', '6')
def f_area_polygon(points):
    pts = _polygon(points)
    s = sp.Add(*[pts[i][0] * pts[(i + 1) % len(pts)][1] - pts[(i + 1) % len(pts)][0] * pts[i][1]
                 for i in range(len(pts))])
    return sp.Abs(s) / 2


@register('perimeter', 'analytic_geometry', 'perimeter([P1, P2, ...])', 'perimeter of a polygon',
          'perimeter([[0, 0], [4, 0], [4, 3]])', '12')
def f_perimeter(points):
    pts = _polygon(points, 2)
    return sp.Add(*[f_distance(pts[i], pts[(i + 1) % len(pts)]) for i in range(len(pts))])


@register('triangle', 'analytic_geometry', 'triangle(A, B, C)',
          'sides, angles (degrees), area, perimeter and centroid of a triangle',
          'triangle([0, 0], [4, 0], [0, 3])',
          'a = 5, b = 3, c = 4, A = 90, B = 36.869897645844, C = 53.130102354156, '
          'area = 6, perimeter = 12, centroid = [4/3, 1]')
def f_triangle(A, B, C):
    pa, pb, pc = _point(A, 'A')[:2], _point(B, 'B')[:2], _point(C, 'C')[:2]
    a, b, c = f_distance(pb, pc), f_distance(pa, pc), f_distance(pa, pb)
    area = f_area_polygon([pa, pb, pc])
    if area.is_zero:
        raise CalcError('the points are collinear')

    def angle_deg(opp, s1, s2):
        value = sp.simplify(sp.acos(sp.simplify((s1 ** 2 + s2 ** 2 - opp ** 2) / (2 * s1 * s2)))
                            * 180 / sp.pi)
        return value if value.is_Rational else sp.Float(value.evalf(STATE.precision + 2),
                                                        STATE.precision - 1)

    return Labeled([('a', a), ('b', b), ('c', c), ('A', angle_deg(a, b, c)),
                    ('B', angle_deg(b, a, c)), ('C', angle_deg(c, a, b)), ('area', area),
                    ('perimeter', sp.simplify(a + b + c)),
                    ('centroid', [(pa[0] + pb[0] + pc[0]) / 3, (pa[1] + pb[1] + pc[1]) / 3])])


def _cross2(o, a, b):
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


@register('convex_hull', 'analytic_geometry', 'convex_hull(points)',
          'vertices of the convex hull, counterclockwise (monotone chain)',
          'convex_hull([[0, 0], [2, 0], [1, 1], [2, 2], [0, 2]])',
          '[[0, 0], [2, 0], [2, 2], [0, 2]]')
def f_convex_hull(points):
    pts = sorted({tuple(p) for p in _polygon(points, 1)},
                 key=lambda p: (p[0].evalf(30), p[1].evalf(30)))
    for p in pts:
        if not (p[0].is_real and p[1].is_real):
            raise CalcError('points must have real coordinates')
    if len(pts) <= 2:
        return [list(p) for p in pts]
    lower, upper = [], []
    for p in pts:
        while len(lower) >= 2 and (_cross2(lower[-2], lower[-1], p) <= 0) == sp.true:
            lower.pop()
        lower.append(p)
    for p in reversed(pts):
        while len(upper) >= 2 and (_cross2(upper[-2], upper[-1], p) <= 0) == sp.true:
            upper.pop()
        upper.append(p)
    return [list(p) for p in lower[:-1] + upper[:-1]]


@register('point_in_polygon', 'analytic_geometry', 'point_in_polygon(P, polygon)',
          'true if P is inside or on the boundary of the polygon',
          'point_in_polygon([1, 1], [[0, 0], [4, 0], [4, 3], [0, 3]])', 'true')
def f_point_in_polygon(P, polygon):
    px, py = _point(P, 'P')[:2]
    pts = _polygon(polygon)
    inside = False
    n = len(pts)
    for i in range(n):
        (x1, y1), (x2, y2) = pts[i], pts[(i + 1) % n]
        if _cross2((x1, y1), (x2, y2), (px, py)) == 0 and \
                (sp.Min(x1, x2) <= px) == sp.true and (px <= sp.Max(x1, x2)) == sp.true and \
                (sp.Min(y1, y2) <= py) == sp.true and (py <= sp.Max(y1, y2)) == sp.true:
            return True
        if ((y1 > py) == sp.true) != ((y2 > py) == sp.true):
            xcross = x1 + (py - y1) * (x2 - x1) / (y2 - y1)
            if (px < xcross) == sp.true:
                inside = not inside
    return inside


@register('closest_pair', 'analytic_geometry', 'closest_pair(points)',
          'two closest points and their distance (at most 2000 points)',
          'closest_pair([[0, 0], [5, 5], [1, 1], [9, 0]])',
          'distance = sqrt(2) ≈ 1.4142135623731, pair = [[0, 0], [1, 1]]')
def f_closest_pair(points):
    pts = [_point(p, 'point') for p in _seq(points, 'points', 2000)]
    if len(pts) < 2:
        raise CalcError('needs at least 2 points')
    best = None
    for i in range(len(pts)):
        for j in range(i + 1, len(pts)):
            d2 = sp.Add(*[(a - b) ** 2 for a, b in zip(pts[i], pts[j])])
            if best is None or (d2 < best[0]) == sp.true:
                best = (d2, pts[i], pts[j])
    return Labeled([('distance', sp.sqrt(best[0])), ('pair', [best[1], best[2]])])


@register('is_convex_polygon', 'analytic_geometry', 'is_convex_polygon(points)',
          'true if the polygon (vertices in order) is convex',
          'is_convex_polygon([[0, 0], [2, 0], [1, 1], [2, 2], [0, 2]])', 'false')
def f_is_convex_polygon(points):
    pts = _polygon(points)
    signs = set()
    n = len(pts)
    for i in range(n):
        c = _cross2(pts[i], pts[(i + 1) % n], pts[(i + 2) % n])
        if c.is_zero:
            continue
        signs.add(bool(c > 0))
    return len(signs) <= 1


# --- 4. Geometry: differential, algebraic, projective, spherical, hyperbolic, ... --------------

@register('curvature', 'advanced_geometry', 'curvature(f, x) / curvature([x(t), y(t)], t)',
          'curvature of a graph y = f(x) or of a plane curve', 'curvature([cos(t), sin(t)], t)',
          '1')
def f_curvature(f, t):
    t = _symbol(t)
    f = _unwrap(f)
    if isinstance(f, (list, tuple)):
        xt, yt = _field(f, 2, 'curve')
        dx, dy = sp.diff(xt, t), sp.diff(yt, t)
        ddx, ddy = sp.diff(dx, t), sp.diff(dy, t)
        return sp.simplify(sp.Abs(dx * ddy - dy * ddx) / (dx ** 2 + dy ** 2) ** sp.Rational(3, 2))
    f = _expr(f, 'f')
    d1, d2 = sp.diff(f, t), sp.diff(f, t, 2)
    return sp.simplify(sp.Abs(d2) / (1 + d1 ** 2) ** sp.Rational(3, 2))


@register('arc_length', 'advanced_geometry', 'arc_length(f, x, a, b) / '
          'arc_length([x(t), y(t)], t, a, b)', 'length of a curve',
          'arc_length([cos(t), sin(t)], t, 0, pi)', 'pi ≈ 3.14159265358979')
def f_arc_length(f, t, a, b):
    t = _symbol(t)
    f = _unwrap(f)
    if isinstance(f, (list, tuple)):
        comps = _field(f, what='curve')
        speed = sp.sqrt(sp.Add(*[sp.diff(c, t) ** 2 for c in comps]))
    else:
        speed = sp.sqrt(1 + sp.diff(_expr(f, 'f'), t) ** 2)
    speed = sp.simplify(speed)
    return sp.integrate(speed, (t, _expr(a, 'a'), _expr(b, 'b')))


@register('groebner', 'advanced_geometry', 'groebner([polys], [vars])',
          'Gröbner basis (lex order) of a polynomial system',
          'groebner([x^2 + y^2 - 1, x - y], [x, y])',
          '[x - y, 2*y^2 - 1]')
def f_groebner(polys, variables):
    ps = [_expr(p, 'polynomial') for p in _seq(polys, 'polynomials')]
    return list(sp.groebner(ps, *_symbols(variables), order='lex'))


@register('resultant', 'advanced_geometry', 'resultant(p, q, x)',
          'resultant: eliminates x; zero iff p and q have a common root',
          'resultant(x^2 - y, x - 1, x)', '1 - y')
def f_resultant(p, q, x):
    return sp.resultant(_expr(p, 'p'), _expr(q, 'q'), _symbol(x))


@register('homogeneous', 'advanced_geometry', 'homogeneous(P)',
          'homogeneous coordinates [x, y, 1] of a point', 'homogeneous([2, 3])', '[2, 3, 1]')
def f_homogeneous(P):
    return _point(P) + [sp.Integer(1)]


@register('dehomogenize', 'advanced_geometry', 'dehomogenize(P)',
          'affine point from homogeneous coordinates', 'dehomogenize([4, 6, 2])', '[2, 3]')
def f_dehomogenize(P):
    p = _point(P)
    if p[-1].is_zero:
        raise CalcError('a point at infinity has no affine coordinates')
    return [c / p[-1] for c in p[:-1]]


@register('cross_ratio', 'advanced_geometry', 'cross_ratio(a, b, c, d)',
          'cross ratio (a,b;c,d) of four collinear points (projective invariant)',
          'cross_ratio(0, 1, 2, 3)', '4/3 ≈ 1.33333333333333')
def f_cross_ratio(a, b, c, d):
    a, b, c, d = (_expr(v) for v in (a, b, c, d))
    den = (c - b) * (d - a)
    if den.is_zero:
        raise CalcError('points must be distinct')
    return sp.simplify((c - a) * (d - b) / den)


@register('haversine', 'advanced_geometry', 'haversine(lat1, lon1, lat2, lon2, R=6371)',
          'great-circle distance on a sphere (degrees in, same unit as R out; Earth in km)',
          'haversine(0, 0, 0, 90, 1)', 'pi/2 ≈ 1.5707963267949')
def f_haversine(lat1, lon1, lat2, lon2, R=6371):
    p1, l1, p2, l2 = (_real(v) * sp.pi / 180 for v in (lat1, lon1, lat2, lon2))
    h = sp.sin((p2 - p1) / 2) ** 2 + sp.cos(p1) * sp.cos(p2) * sp.sin((l2 - l1) / 2) ** 2
    return sp.simplify(2 * _expr(R, 'R') * sp.asin(sp.sqrt(h)))


@register('spherical_excess', 'advanced_geometry', 'spherical_excess(A, B, C, R=1)',
          'area of a spherical triangle from its angles: R^2*(A + B + C - pi)',
          'spherical_excess(90°, 90°, 90°)', 'pi/2 ≈ 1.5707963267949')
def f_spherical_excess(A, B, C, R=1):
    e = _expr(A) + _expr(B) + _expr(C) - sp.pi
    return _expr(R, 'R') ** 2 * e


@register('hyperbolic_distance', 'advanced_geometry', 'hyperbolic_distance(z1, z2)',
          'distance in the Poincaré upper half-plane (points as complex numbers, Im > 0)',
          'hyperbolic_distance(I, 2I)', 'log(2) ≈ 0.693147180559945')
def f_hyperbolic_distance(z1, z2):
    z1, z2 = _number(z1, 'z1'), _number(z2, 'z2')
    if not (sp.im(z1) > 0 and sp.im(z2) > 0):
        raise CalcError('points must have positive imaginary part')
    d = sp.acosh(1 + sp.Abs(z1 - z2) ** 2 / (2 * sp.im(z1) * sp.im(z2)))
    return min([sp.simplify(d.rewrite(sp.log)), sp.simplify(d)], key=sp.count_ops)


@register('hyperbolic_area', 'advanced_geometry', 'hyperbolic_area(A, B, C)',
          'area of a hyperbolic triangle (curvature -1): pi - (A + B + C)',
          'hyperbolic_area(pi/6, pi/6, pi/6)', 'pi/2 ≈ 1.5707963267949')
def f_hyperbolic_area(A, B, C):
    return sp.pi - (_expr(A) + _expr(B) + _expr(C))


def _simplest(e):
    """simplify(), also trying exponentials for hyperbolic functions."""
    cands = [sp.simplify(e)]
    if e.has(sp.sinh, sp.cosh, sp.tanh, sp.coth):
        alt = sp.simplify(e.rewrite(sp.exp))
        if not alt.has(sp.I) or e.has(sp.I):
            cands.append(alt)
    return min(cands, key=sp.count_ops)


def _metric(g, coords):
    G = _square(g, 'metric')
    xs = _symbols(coords)
    if G.rows != len(xs) or len(xs) > 4:
        raise CalcError('metric size must match the coordinates (at most 4)')
    if G.det() == 0:
        raise CalcError('metric must be invertible')
    return G, xs


def _christoffel(G, xs):
    n = len(xs)
    Ginv = sp.simplify(G.inv())
    return [[[sp.simplify(sp.Rational(1, 2) * sp.Add(*[
        Ginv[a, d] * (sp.diff(G[d, c], xs[b]) + sp.diff(G[d, b], xs[c]) - sp.diff(G[b, c], xs[d]))
        for d in range(n)])) for c in range(n)] for b in range(n)] for a in range(n)]


@register('christoffel', 'advanced_geometry', 'christoffel(g, coords)',
          'nonzero Christoffel symbols Gamma^a_bc of a metric (Riemannian geometry)',
          'christoffel([[1, 0], [0, sin(t)^2]], [t, p])',
          'Gamma^t_pp = -sin(2*t)/2\nGamma^p_tp = Gamma^p_pt = 1/tan(t)')
def f_christoffel(g, coords):
    G, xs = _metric(g, coords)
    gam = _christoffel(G, xs)
    n = len(xs)
    lines, done = [], set()
    for a in range(n):
        for b in range(n):
            for c in range(n):
                v = gam[a][b][c]
                if v == 0 or (a, c, b) in done:
                    continue
                done.add((a, b, c))
                names = f'Gamma^{xs[a]}_{xs[b]}{xs[c]}'
                if b != c:
                    names += f' = Gamma^{xs[a]}_{xs[c]}{xs[b]}'
                lines.append(f'{names} = {sstr(v)}')
    return Text('\n'.join(lines) if lines else 'all Christoffel symbols are 0 (flat coordinates)')


@register('scalar_curvature', 'advanced_geometry', 'scalar_curvature(g, coords)',
          'Ricci scalar curvature of a metric',
          'scalar_curvature([[r^2, 0], [0, r^2 sin(t)^2]], [t, p])',
          '2/r^2')
def f_scalar_curvature(g, coords):
    G, xs = _metric(g, coords)
    n = len(xs)
    gam = _christoffel(G, xs)
    Ginv = sp.simplify(G.inv())

    def riemann(a, b, c, d):
        return (sp.diff(gam[a][d][b], xs[c]) - sp.diff(gam[a][c][b], xs[d])
                + sp.Add(*[gam[a][c][e] * gam[e][d][b] - gam[a][d][e] * gam[e][c][b]
                           for e in range(n)]))

    ricci = [[sp.Add(*[riemann(a, b, a, d) for a in range(n)]) for d in range(n)]
             for b in range(n)]
    return _simplest(sp.Add(*[Ginv[b, d] * ricci[b][d] for b in range(n) for d in range(n)]))


@register('gaussian_curvature', 'advanced_geometry', 'gaussian_curvature(g, coords)',
          'Gaussian curvature of a 2D metric (half the scalar curvature)',
          'gaussian_curvature([[1, 0], [0, cosh(u)^2]], [u, v])', '-1')
def f_gaussian_curvature(g, coords):
    G, xs = _metric(g, coords)
    if len(xs) != 2:
        raise CalcError('gaussian_curvature needs a 2D metric')
    return _simplest(f_scalar_curvature(g, coords) / 2)


@register('similarity_dim', 'advanced_geometry', 'similarity_dim(N, r)',
          'fractal dimension of a shape made of N copies scaled by r: log N / log(1/r)',
          'similarity_dim(4, 1/3)', 'log(4)/log(3) ≈ 1.26185950714291')
def f_similarity_dim(N, r):
    N, r = _positive(N, 'N'), _positive(r, 'r')
    if (r >= 1) == sp.true:
        raise CalcError('r must be between 0 and 1')
    return sp.log(N) / sp.log(1 / r)


@register('mandelbrot', 'advanced_geometry', 'mandelbrot(c, maxiter=100)',
          'Mandelbrot test: iterations until |z| > 2, or in_set = true',
          'mandelbrot(1 + I)', 'in_set = false, iterations = 2')
def f_mandelbrot(c, maxiter=100):
    c = complex(sp.N(_number(c, 'c')))
    n = _int(maxiter, 'maxiter', 1, MAX_ITERATIONS)
    z = 0j
    for i in range(n):
        z = z * z + c
        if abs(z) > 2:
            return Labeled([('in_set', False), ('iterations', i + 1)])
    return Labeled([('in_set', True), ('iterations', n)])


@register('hamilton', 'advanced_geometry', 'hamilton(H, q, p)',
          "Hamilton's equations dq/dt = dH/dp, dp/dt = -dH/dq (symplectic geometry)",
          'hamilton(p^2/2 + q^2/2, q, p)', 'dq/dt = p, dp/dt = -q')
def f_hamilton(H, q, p):
    H = _expr(H, 'H')
    qs, ps = _symbols(q), _symbols(p)
    if len(qs) != len(ps):
        raise CalcError('q and p must have the same number of variables')
    items = []
    for qi, pi in zip(qs, ps):
        items.append((f'd{qi}/dt', sp.diff(H, pi)))
    for qi, pi in zip(qs, ps):
        items.append((f'd{pi}/dt', -sp.diff(H, qi)))
    return Labeled(items)


@register('poisson', 'advanced_geometry', 'poisson(f, g, q, p)', 'Poisson bracket {f, g}',
          'poisson(q, p, q, p)', '1')
def f_poisson(f, g, q, p):
    f, g = _expr(f, 'f'), _expr(g, 'g')
    qs, ps = _symbols(q), _symbols(p)
    return sp.simplify(sp.Add(*[sp.diff(f, a) * sp.diff(g, b) - sp.diff(f, b) * sp.diff(g, a)
                                for a, b in zip(qs, ps)]))


@register('is_convex', 'advanced_geometry', 'is_convex(f, x) / is_convex(f, [x, y])',
          'true if the function is convex on the reals (Hessian positive semidefinite)',
          'is_convex(x^2 + y^2, [x, y])', 'true')
def f_is_convex(f, variables=None):
    f = _expr(f, 'f')
    vs = _symbols(variables) if variables is not None else [_free_var(f)]
    H = sp.hessian(f, vs)
    if len(vs) == 1:
        from sympy.calculus.util import is_convex
        return is_convex(f, vs[0], domain=sp.S.Reals)
    if H.free_symbols:
        r = sp.Matrix(H).is_positive_semidefinite
    else:
        r = sp.Matrix(H).is_positive_semidefinite
    if r is None:
        raise CalcError('could not decide')
    return r

# --- 5. Statistics and probability: random variables and distributions ----------------------

def _rv_name(prefix):
    STATE.rv_counter += 1
    return f'{prefix}{STATE.rv_counter}'


def _stats():
    from sympy import stats
    return stats


@register('die', 'probability', 'die(n=6)', 'random variable: a fair n-sided die (each call '
          'is a new independent die)', 'prob(die() + die() == 7)', '1/6 ≈ 0.166666666666667')
def f_die(n=6):
    return _stats().Die(_rv_name('D'), _int(n, 'sides', 1, 1000))


@register('coin', 'probability', 'coin(p=1/2)', 'random variable: 1 (heads) with probability p, '
          'else 0', 'mean(coin(0.3))', '0.3')
def f_coin(p=sp.Rational(1, 2) if sp else None):
    return _stats().Bernoulli(_rv_name('B'), _prob(p))


@register('binomial_rv', 'probability', 'binomial_rv(n, p)', 'random variable: number of '
          'successes in n trials', 'prob(binomial_rv(4, 1/2) >= 3)', '5/16 = 0.3125')
def f_binomial_rv(n, p):
    return _stats().Binomial(_rv_name('X'), _int(n, 'n', 0, 10_000), _prob(p))


@register('poisson_rv', 'probability', 'poisson_rv(lam)', 'random variable: Poisson distribution',
          'var(poisson_rv(3))', '3')
def f_poisson_rv(lam):
    return _stats().Poisson(_rv_name('X'), _positive(lam, 'lam'))


@register('geometric_rv', 'probability', 'geometric_rv(p)',
          'random variable: trials until the first success', 'mean(geometric_rv(1/4))', '4')
def f_geometric_rv(p):
    return _stats().Geometric(_rv_name('X'), _prob(p))


@register('normal_rv', 'probability', 'normal_rv(mu, sigma)', 'random variable: normal '
          'distribution', 'prob(normal_rv(0, 1) < 0)', '1/2 = 0.5')
def f_normal_rv(mu, sigma):
    return _stats().Normal(_rv_name('X'), _expr(mu, 'mu'), _positive(sigma, 'sigma'))


@register('uniform_rv', 'probability', 'uniform_rv(a, b)', 'random variable: uniform on a..b',
          'var(uniform_rv(0, 6))', '3')
def f_uniform_rv(a, b):
    return _stats().Uniform(_rv_name('U'), _real(a, 'a'), _real(b, 'b'))


@register('exponential_rv', 'probability', 'exponential_rv(lam)',
          'random variable: exponential distribution with rate lam', 'mean(exponential_rv(4))',
          '1/4 = 0.25')
def f_exponential_rv(lam):
    return _stats().Exponential(_rv_name('T'), _positive(lam, 'lam'))


@register('prob', 'probability', 'prob(condition) / prob(condition, given)',
          'probability of an event about random variables',
          'prob(die() > 4)', '1/3 ≈ 0.333333333333333')
def f_prob(cond, given=None):
    cond = _unwrap(cond)
    if not isinstance(cond, sp.Basic):
        raise CalcError('prob needs a condition such as die() > 4')
    st = _stats()
    return st.P(cond, _unwrap(given)) if given is not None else st.P(cond)


@register('expect', 'probability', 'expect(X)', 'expected value E(X) of a random expression',
          'expect(die()^2)', '91/6 ≈ 15.1666666666667')
def f_expect(X):
    return _stats().E(_expr(X, 'X'))


@register('binom_pmf', 'probability', 'binom_pmf(k, n, p)', 'P(X = k) for X ~ Bin(n, p)',
          'binom_pmf(2, 4, 1/2)', '3/8 = 0.375')
def f_binom_pmf(k, n, p):
    n = _int(n, 'n', 0, 10 ** 6)
    k = _int(k, 'k')
    p = _prob(p)
    if not 0 <= k <= n:
        return sp.Integer(0)
    return sp.binomial(n, k) * p ** k * (1 - p) ** (n - k)


@register('binom_cdf', 'probability', 'binom_cdf(k, n, p)', 'P(X <= k) for X ~ Bin(n, p)',
          'binom_cdf(1, 3, 1/2)', '1/2 = 0.5')
def f_binom_cdf(k, n, p):
    n = _int(n, 'n', 0, 10_000)
    k = min(_int(k, 'k'), n)
    return sp.Add(*[f_binom_pmf(i, n, p) for i in range(0, k + 1)])


@register('poisson_pmf', 'probability', 'poisson_pmf(k, lam)', 'P(X = k) for X ~ Po(lam)',
          'poisson_pmf(0, 2)', 'exp(-2) ≈ 0.135335283236613')
def f_poisson_pmf(k, lam):
    k, lam = _int(k, 'k', 0, 10 ** 5), _positive(lam, 'lam')
    return sp.exp(-lam) * lam ** k / sp.factorial(k)


@register('poisson_cdf', 'probability', 'poisson_cdf(k, lam)', 'P(X <= k) for X ~ Po(lam)',
          'poisson_cdf(1, 2)', '3*exp(-2) ≈ 0.406005849709838')
def f_poisson_cdf(k, lam):
    k = _int(k, 'k', 0, 10_000)
    return sp.simplify(sp.Add(*[f_poisson_pmf(i, lam) for i in range(k + 1)]))


@register('geom_pmf', 'probability', 'geom_pmf(k, p)', 'P(first success on trial k)',
          'geom_pmf(3, 1/2)', '1/8 = 0.125')
def f_geom_pmf(k, p):
    k, p = _int(k, 'k', 1), _prob(p)
    return (1 - p) ** (k - 1) * p


@register('exp_cdf', 'probability', 'exp_cdf(x, lam)', 'P(T <= x) for an exponential variable',
          'exp_cdf(1, 2)', '1 - exp(-2) ≈ 0.864664716763387')
def f_exp_cdf(x, lam):
    x, lam = _real(x, 'x'), _positive(lam, 'lam')
    return sp.Integer(0) if (x < 0) == sp.true else 1 - sp.exp(-lam * x)


def _f(v):
    return sp.Float(v, STATE.precision)


def _norm_cdf(z):
    return (1 + mpmath.erf(z / mpmath.sqrt(2))) / 2


@register('normal_pdf', 'probability', 'normal_pdf(x, mu=0, sigma=1)', 'normal density',
          'normal_pdf(0)', '0.398942280401433')
def f_normal_pdf(x, mu=0, sigma=1):
    with mpmath.workdps(STATE.precision + 10):
        x, m, s = _mp(x, 'x'), _mp(mu, 'mu'), _mp(_positive(sigma, 'sigma'))
        return _f(mpmath.npdf(x, m, s))


@register('normal_cdf', 'probability', 'normal_cdf(x, mu=0, sigma=1)', 'P(X <= x), X normal',
          'normal_cdf(1.96)', '0.97500210485178')
def f_normal_cdf(x, mu=0, sigma=1):
    with mpmath.workdps(STATE.precision + 10):
        x, m, s = _mp(x, 'x'), _mp(mu, 'mu'), _mp(_positive(sigma, 'sigma'))
        return _f(_norm_cdf((x - m) / s))


@register('normal_inv', 'probability', 'normal_inv(p, mu=0, sigma=1)',
          'quantile: x with P(X <= x) = p', 'normal_inv(0.975)', '1.95996398454005')
def f_normal_inv(p, mu=0, sigma=1):
    p = _prob(p)
    if p in (0, 1):
        raise CalcError('p must be strictly between 0 and 1')
    with mpmath.workdps(STATE.precision + 10):
        q, m, s = _mp(p), _mp(mu, 'mu'), _mp(_positive(sigma, 'sigma'))
        return _f(m + s * mpmath.sqrt(2) * mpmath.erfinv(2 * q - 1))


def _t_cdf(t, df):
    x = df / (df + t * t)
    tail = mpmath.betainc(df / 2, mpmath.mpf(1) / 2, 0, x, regularized=True) / 2
    return 1 - tail if t > 0 else tail


def _chi2_cdf(x, k):
    if x <= 0:
        return mpmath.mpf(0)
    return mpmath.gammainc(k / 2, 0, x / 2, regularized=True)


def _invert(cdf, p, lo, hi):
    """Monotone cdf: find x with cdf(x) = p by bisection, expanding the bracket."""
    for _ in range(200):
        if cdf(lo) <= p:
            break
        lo = lo * 2 if lo < 0 else lo - 1
    for _ in range(200):
        if cdf(hi) >= p:
            break
        hi = hi * 2 if hi > 0 else hi + 1
    for _ in range(400):
        mid = (lo + hi) / 2
        if cdf(mid) < p:
            lo = mid
        else:
            hi = mid
        if hi - lo <= mpmath.mpf(10) ** (-(STATE.precision + 5)) * max(1, abs(mid)):
            break
    return (lo + hi) / 2


@register('t_cdf', 'probability', 't_cdf(t, df)', "Student's t distribution P(T <= t)",
          't_cdf(2, 10)', '0.96330598261463')
def f_t_cdf(t, df):
    with mpmath.workdps(STATE.precision + 10):
        return _f(_t_cdf(_mp(t, 't'), _mp(_positive(df, 'df'))))


@register('t_inv', 'probability', 't_inv(p, df)', "quantile of Student's t distribution",
          't_inv(0.975, 10)', '2.22813885198627')
def f_t_inv(p, df):
    p = _prob(p)
    if p in (0, 1):
        raise CalcError('p must be strictly between 0 and 1')
    with mpmath.workdps(STATE.precision + 10):
        d = _mp(_positive(df, 'df'))
        return _f(_invert(lambda t: _t_cdf(t, d), _mp(p), mpmath.mpf(-10), mpmath.mpf(10)))


@register('chi2_cdf', 'probability', 'chi2_cdf(x, df)', 'chi-square distribution P(X <= x)',
          'chi2_cdf(3.84, 1)', '0.949956478751295')
def f_chi2_cdf(x, df):
    with mpmath.workdps(STATE.precision + 10):
        return _f(_chi2_cdf(_mp(x, 'x'), _mp(_positive(df, 'df'))))


@register('chi2_inv', 'probability', 'chi2_inv(p, df)', 'quantile of the chi-square distribution',
          'chi2_inv(0.95, 1)', '3.84145882069413')
def f_chi2_inv(p, df):
    p = _prob(p)
    if p in (0, 1):
        raise CalcError('p must be strictly between 0 and 1')
    with mpmath.workdps(STATE.precision + 10):
        d = _mp(_positive(df, 'df'))
        return _f(_invert(lambda x: _chi2_cdf(x, d), _mp(p), mpmath.mpf(0), mpmath.mpf(10)))


# --- inferential and Bayesian statistics -------------------------------------------------------

def _mean_sd(data):
    n = len(data)
    m = sp.Add(*data) / n
    s = sp.sqrt(_variance(data, True))
    return n, m, s


def _two_sided_t(t, df):
    return 2 * (1 - _t_cdf(abs(t), df))


@register('ci_mean', 'inference', 'ci_mean(data, level=0.95)',
          't confidence interval for the mean', 'ci_mean([4, 5, 6, 5, 4, 6], 0.95)',
          'mean = 5, low = 4.06135622847264, high = 5.93864377152736')
def f_ci_mean(data, level=sp.Rational(95, 100) if sp else None):
    xs = _reals(data, 'data', 2)
    level = _prob(level, 'level')
    n, m, s = _mean_sd(xs)
    with mpmath.workdps(STATE.precision + 10):
        d = mpmath.mpf(n - 1)
        t = _invert(lambda v: _t_cdf(v, d), (1 + _mp(level)) / 2, mpmath.mpf(0), mpmath.mpf(10))
        half = t * _mpf(s / sp.sqrt(n))
        mm = _mpf(m)
        return Labeled([('mean', m), ('low', _f(mm - half)), ('high', _f(mm + half))])


@register('ci_prop', 'inference', 'ci_prop(k, n, level=0.95)',
          'Wilson confidence interval for a proportion k/n', 'ci_prop(40, 100)',
          'p = 2/5 = 0.4, low = 0.309401286432459, high = 0.497997413208938')
def f_ci_prop(k, n, level=sp.Rational(95, 100) if sp else None):
    n = _int(n, 'n', 1)
    k = _int(k, 'k', 0, n)
    level = _prob(level, 'level')
    with mpmath.workdps(STATE.precision + 10):
        z = mpmath.sqrt(2) * mpmath.erfinv(_mp(level))
        ph = mpmath.mpf(k) / n
        den = 1 + z ** 2 / n
        centre = (ph + z ** 2 / (2 * n)) / den
        half = z * mpmath.sqrt(ph * (1 - ph) / n + z ** 2 / (4 * n * n)) / den
        return Labeled([('p', sp.Rational(k, n)), ('low', _f(centre - half)),
                        ('high', _f(centre + half))])


@register('ttest', 'inference', 'ttest(data, mu0)', 'one-sample t-test, two-sided p-value',
          'ttest([5.1, 4.9, 5.6, 5.8, 6.0], 5)',
          't = 2.30407373153913, df = 4, p = 0.0825682967457738')
def f_ttest(data, mu0):
    xs = _reals(data, 'data', 2)
    n, m, s = _mean_sd(xs)
    if s.is_zero:
        raise CalcError('all values are equal; t is undefined')
    t = (m - _real(mu0, 'mu0')) / (s / sp.sqrt(n))
    with mpmath.workdps(STATE.precision + 10):
        tv = _mpf(t)
        return Labeled([('t', _f(tv)), ('df', n - 1), ('p', _f(_two_sided_t(tv, n - 1)))])


@register('ttest2', 'inference', 'ttest2(a, b)', "Welch's two-sample t-test, two-sided p-value",
          'ttest2([20, 22, 19, 21], [25, 27, 26, 24])',
          't = -5.47722557505166, df = 6.0, p = 0.00154742121454094')
def f_ttest2(a, b):
    xa, xb = _reals(a, 'a', 2), _reals(b, 'b', 2)
    na, ma, sa = _mean_sd(xa)
    nb, mb, sb = _mean_sd(xb)
    va, vb = sa ** 2 / na, sb ** 2 / nb
    if (va + vb).is_zero:
        raise CalcError('no variation in the data; t is undefined')
    t = (ma - mb) / sp.sqrt(va + vb)
    df = (va + vb) ** 2 / (va ** 2 / (na - 1) + vb ** 2 / (nb - 1))
    with mpmath.workdps(STATE.precision + 10):
        tv = _mpf(t)
        dv = _mpf(df)
        return Labeled([('t', _f(tv)), ('df', _f(dv)), ('p', _f(_two_sided_t(tv, dv)))])


@register('ztest', 'inference', 'ztest(data, mu0, sigma)',
          'z-test with known sigma, two-sided p-value', 'ztest([102, 98, 105, 101], 100, 3)',
          'z = 1.0, p = 0.317310507862914')
def f_ztest(data, mu0, sigma):
    xs = _reals(data, 'data')
    n = len(xs)
    z = (sp.Add(*xs) / n - _real(mu0, 'mu0')) / (_positive(sigma, 'sigma') / sp.sqrt(n))
    with mpmath.workdps(STATE.precision + 10):
        zv = _mpf(z)
        return Labeled([('z', _f(zv)), ('p', _f(2 * (1 - _norm_cdf(abs(zv)))))])


@register('chi2_test', 'inference', 'chi2_test(observed, expected=uniform) / chi2_test(table)',
          'chi-square goodness-of-fit test, or independence test for a table',
          'chi2_test([18, 22, 20, 40])', 'chi2 = 12.32, df = 3, p = 0.00636362999519527')
def f_chi2_test(observed, expected=None):
    obs = _unwrap(observed)
    if isinstance(obs, (list, tuple)) and obs and all(isinstance(r, (list, tuple)) for r in obs):
        M = _matrix(obs, 'table')
        if M.rows < 2 or M.cols < 2:
            raise CalcError('table needs at least 2 rows and 2 columns')
        total = sum(M)
        rows = [sum(M.row(i)) for i in range(M.rows)]
        cols = [sum(M.col(j)) for j in range(M.cols)]
        chi = sp.Add(*[(M[i, j] - rows[i] * cols[j] / total) ** 2 / (rows[i] * cols[j] / total)
                       for i in range(M.rows) for j in range(M.cols)])
        df = (M.rows - 1) * (M.cols - 1)
    else:
        o = _reals(obs, 'observed', 2)
        total = sp.Add(*o)
        e = _reals(expected, 'expected') if expected is not None else [total / len(o)] * len(o)
        if len(e) != len(o):
            raise CalcError('observed and expected must have the same length')
        etotal = sp.Add(*e)
        e = [v * total / etotal for v in e]
        if any(not (v > 0) for v in e):
            raise CalcError('expected counts must be positive')
        chi = sp.Add(*[(a - b) ** 2 / b for a, b in zip(o, e)])
        df = len(o) - 1
    with mpmath.workdps(STATE.precision + 10):
        cv = _mpf(chi)
        p = 1 - _chi2_cdf(cv, mpmath.mpf(df))
        return Labeled([('chi2', chi if chi.is_Integer else _f(cv)), ('df', df), ('p', _f(p))])


@register('binom_test', 'inference', 'binom_test(k, n, p=1/2)',
          'exact two-sided binomial test (sum of outcomes no more likely than k)',
          'binom_test(9, 10)', '11/512 = 0.021484375')
def f_binom_test(k, n, p=sp.Rational(1, 2) if sp else None):
    n = _int(n, 'n', 1, 10_000)
    k = _int(k, 'k', 0, n)
    p = _prob(p)
    probs = [f_binom_pmf(i, n, p) for i in range(n + 1)]
    pk = probs[k]
    tol = 1 + sp.Rational(1, 10 ** 7)
    return sp.Min(1, sp.Add(*[q for q in probs if (q <= pk * tol) == sp.true]))


@register('corr', 'regression', 'corr(xs, ys)', 'Pearson correlation coefficient r',
          'corr([1, 2, 3, 4], [2, 4, 5, 4])', '7*sqrt(95)/95 ≈ 0.718184846459608')
def f_corr(xs, ys):
    x, y = _paired(xs, ys)
    n = len(x)
    mx, my = sp.Add(*x) / n, sp.Add(*y) / n
    sxy = sp.Add(*[(a - mx) * (b - my) for a, b in zip(x, y)])
    sxx = sp.Add(*[(a - mx) ** 2 for a in x])
    syy = sp.Add(*[(b - my) ** 2 for b in y])
    if sxx.is_zero or syy.is_zero:
        raise CalcError('correlation is undefined when a variable is constant')
    return sp.radsimp(sxy / sp.sqrt(sxx * syy))


def _paired(xs, ys, minimum=2):
    x, y = _reals(xs, 'xs', minimum), _reals(ys, 'ys', minimum)
    if len(x) != len(y):
        raise CalcError('xs and ys must have the same length')
    return x, y


@register('cov', 'regression', 'cov(xs, ys)', 'sample covariance',
          'cov([1, 2, 3, 4], [2, 4, 5, 4])', '7/6 ≈ 1.16666666666667')
def f_cov(xs, ys):
    x, y = _paired(xs, ys)
    n = len(x)
    mx, my = sp.Add(*x) / n, sp.Add(*y) / n
    return sp.Add(*[(a - mx) * (b - my) for a, b in zip(x, y)]) / (n - 1)


def _ranks(values):
    order = sorted(range(len(values)), key=lambda i: values[i].evalf(30))
    ranks = [None] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        r = sp.Rational(i + j + 2, 2)
        for k in range(i, j + 1):
            ranks[order[k]] = r
        i = j + 1
    return ranks


@register('spearman', 'regression', 'spearman(xs, ys)', 'Spearman rank correlation',
          'spearman([1, 2, 3, 4], [10, 20, 40, 30])', '4/5 = 0.8')
def f_spearman(xs, ys):
    x, y = _paired(xs, ys)
    return f_corr(_ranks(x), _ranks(y))


@register('linreg', 'regression', 'linreg(xs, ys)', 'least-squares line y = k*x + m with r^2',
          'linreg([1, 2, 3, 4], [3, 5, 7, 9])', 'line = y = 2*x + 1, k = 2, m = 1, r2 = 1')
def f_linreg(xs, ys):
    x, y = _paired(xs, ys)
    n = len(x)
    mx, my = sp.Add(*x) / n, sp.Add(*y) / n
    sxx = sp.Add(*[(a - mx) ** 2 for a in x])
    if sxx.is_zero:
        raise CalcError('all x values are equal')
    sxy = sp.Add(*[(a - mx) * (b - my) for a, b in zip(x, y)])
    syy = sp.Add(*[(b - my) ** 2 for b in y])
    k = sxy / sxx
    m = my - k * mx
    r2 = sp.Integer(1) if syy.is_zero else sxy ** 2 / (sxx * syy)
    X, Y = sp.Symbol('x'), sp.Symbol('y')
    return Labeled([('line', sp.Eq(Y, k * X + m)), ('k', k), ('m', m), ('r2', r2)])


@register('polyfit', 'regression', 'polyfit(xs, ys, degree)', 'least-squares polynomial in x',
          'polyfit([0, 1, 2, 3], [1, 2, 5, 10], 2)', 'x^2 + 1')
def f_polyfit(xs, ys, degree):
    x, y = _paired(xs, ys, 1)
    d = _int(degree, 'degree', 0, 20)
    if len(x) <= d:
        raise CalcError('needs more points than the degree')
    V = sp.Matrix([[a ** j for j in range(d + 1)] for a in x])
    c = (V.T * V).LUsolve(V.T * sp.Matrix(y))
    X = sp.Symbol('x')
    return sp.Add(*[c[j] * X ** j for j in range(d + 1)])


@register('expfit', 'regression', 'expfit(xs, ys)', 'fit y = a*e^(b*x) (least squares on ln y)',
          'expfit([0, 1, 2], [2, 2 e, 2 e^2])', '2.0*exp(1.0*x)')
def f_expfit(xs, ys):
    x, y = _paired(xs, ys)
    if any((v <= 0) == sp.true for v in y):
        raise CalcError('expfit needs positive y values')
    fit = f_linreg(x, [sp.log(v) for v in y])
    b = sp.Float(sp.N(fit['k'], STATE.precision + 5), STATE.precision)
    a = sp.Float(sp.N(sp.exp(fit['m']), STATE.precision + 5), STATE.precision)
    return a * sp.exp(b * sp.Symbol('x'))


@register('moving_average', 'regression', 'moving_average(data, k)',
          'averages of k consecutive values', 'moving_average([1, 2, 3, 4, 5], 3)', '[2, 3, 4]')
def f_moving_average(data, k):
    xs = _numbers(data, 'data')
    k = _int(k, 'k', 1, len(xs))
    return [sp.Add(*xs[i:i + k]) / k for i in range(len(xs) - k + 1)]


@register('ema', 'regression', 'ema(data, alpha)', 'exponential moving average',
          'ema([10, 20, 30], 1/2)', '[10, 15, 45/2] = [10, 15, 22.5]')
def f_ema(data, alpha):
    xs = _numbers(data, 'data')
    a = _prob(alpha, 'alpha')
    out = [xs[0]]
    for v in xs[1:]:
        out.append(a * v + (1 - a) * out[-1])
    return out


@register('autocorr', 'regression', 'autocorr(data, lag=1)', 'autocorrelation at a lag',
          'autocorr([1, 2, 3, 4, 5], 1)', '2/5 = 0.4')
def f_autocorr(data, lag=1):
    xs = _reals(data, 'data', 2)
    k = _int(lag, 'lag', 0, len(xs) - 1)
    n = len(xs)
    m = sp.Add(*xs) / n
    den = sp.Add(*[(v - m) ** 2 for v in xs])
    if den.is_zero:
        raise CalcError('data are constant')
    return sp.Add(*[(xs[i] - m) * (xs[i + k] - m) for i in range(n - k)]) / den


@register('differences', 'regression', 'differences(data, d=1)', 'differences (repeated d times)',
          'differences([1, 4, 9, 16], 2)', '[2, 2]')
def f_differences(data, d=1):
    xs = _numbers(data, 'data')
    for _ in range(_int(d, 'd', 0, len(xs))):
        xs = [b - a for a, b in zip(xs, xs[1:])]
    return xs


@register('trend', 'regression', 'trend(data)', 'linear trend over time 1, 2, ..., n',
          'trend([3, 5, 7, 9])', 'y = 2*x + 1')
def f_trend(data):
    ys = _reals(data, 'data', 2)
    return f_linreg(list(range(1, len(ys) + 1)), ys)['line']


def _variables(datasets):
    rows = [_reals(r, 'variable', 2) for r in _seq(datasets, 'variables')]
    if len(rows) < 2 or len({len(r) for r in rows}) != 1:
        raise CalcError('give at least 2 variables with the same number of observations')
    return rows


@register('cov_matrix', 'regression', 'cov_matrix([x1, x2, ...])',
          'sample covariance matrix (one list per variable)',
          'cov_matrix([[1, 2, 3], [2, 4, 7]])', '[[1, 5/2], [5/2, 19/3]]')
def f_cov_matrix(datasets):
    rows = _variables(datasets)
    return sp.ImmutableMatrix([[f_cov(a, b) for b in rows] for a in rows])


@register('corr_matrix', 'regression', 'corr_matrix([x1, x2, ...])', 'correlation matrix',
          'corr_matrix([[1, 2, 3], [3, 2, 1]])', '[[1, -1], [-1, 1]]')
def f_corr_matrix(datasets):
    rows = _variables(datasets)
    return sp.ImmutableMatrix([[sp.Integer(1) if i == j else f_corr(a, b)
                                for j, b in enumerate(rows)] for i, a in enumerate(rows)])


@register('bayes', 'inference', 'bayes(prior, likelihood, evidence)',
          "Bayes' theorem P(A|B) = P(B|A)*P(A)/P(B)", 'bayes(0.01, 0.9, 0.05)', '0.18')
def f_bayes(prior, likelihood, evidence):
    ev = _prob(evidence, 'evidence')
    if ev.is_zero:
        raise CalcError('evidence must be positive')
    return _prob(likelihood, 'likelihood') * _prob(prior, 'prior') / ev


@register('bayes_test', 'inference', 'bayes_test(prevalence, sensitivity, specificity)',
          'probability of the condition after a positive test',
          'bayes_test(1%, 99%, 95%)', '1/6 ≈ 0.166666666666667')
def f_bayes_test(prior, sens, spec):
    p, se, sp_ = _prob(prior, 'prevalence'), _prob(sens, 'sensitivity'), _prob(spec, 'specificity')
    den = se * p + (1 - sp_) * (1 - p)
    if den.is_zero:
        raise CalcError('a positive test is impossible with these values')
    return se * p / den


@register('beta_update', 'inference', 'beta_update(a, b, successes, failures)',
          'Bayesian update of a Beta(a, b) prior with binomial data',
          'beta_update(1, 1, 7, 3)', 'a = 8, b = 4, mean = 2/3 ≈ 0.666666666666667')
def f_beta_update(a, b, s, f):
    a2 = _positive(a, 'a') + _nonneg(s, 'successes')
    b2 = _positive(b, 'b') + _nonneg(f, 'failures')
    return Labeled([('a', a2), ('b', b2), ('mean', a2 / (a2 + b2))])


# --- stochastic processes, Markov chains, Monte Carlo ------------------------------------------

@register('poisson_process', 'stochastic', 'poisson_process(lam, t, k)',
          'P(exactly k events in time t) for a Poisson process with rate lam',
          'poisson_process(2, 1, 0)', 'exp(-2) ≈ 0.135335283236613')
def f_poisson_process(lam, t, k):
    return f_poisson_pmf(k, _positive(lam, 'lam') * _positive(t, 't'))


@register('random_walk', 'stochastic', 'random_walk(n, p=1/2)',
          'mean and variance of the position after n steps of +1 (prob p) or -1',
          'random_walk(100, 0.6)', 'mean = 20, variance = 96')
def f_random_walk(n, p=sp.Rational(1, 2) if sp else None):
    n, p = _expr(n, 'n'), _prob(p)
    return Labeled([('mean', n * (2 * p - 1)), ('variance', 4 * n * p * (1 - p))])


@register('gamblers_ruin', 'stochastic', 'gamblers_ruin(i, N, p=1/2)',
          'probability of reaching N before 0 from i, winning each step with probability p',
          'gamblers_ruin(2, 4, 2/3)', '4/5 = 0.8')
def f_gamblers_ruin(i, N, p=sp.Rational(1, 2) if sp else None):
    N = _int(N, 'N', 1)
    i = _int(i, 'i', 0, N)
    p = _prob(p)
    if p == sp.Rational(1, 2):
        return sp.Rational(i, N)
    if p == 0:
        return sp.Integer(1 if i == N else 0)
    r = (1 - p) / p
    return (1 - r ** i) / (1 - r ** N)


def _stochastic(P):
    M = _square(P, 'transition matrix')
    for i in range(M.rows):
        if sp.simplify(sum(M.row(i)) - 1) != 0:
            raise CalcError('each row of the transition matrix must sum to 1')
    return M


@register('markov', 'stochastic', 'markov(P, start, n)',
          'distribution after n steps of a Markov chain (rows of P sum to 1)',
          'markov([[0.9, 0.1], [0.5, 0.5]], [1, 0], 2)', '[0.86, 0.14]')
def f_markov(P, start, n):
    M = _stochastic(P)
    v = _vector(start, 'start distribution')
    if len(v) != M.rows:
        raise CalcError('start distribution has the wrong length')
    return list(v.T * M ** _int(n, 'n', 0, 10 ** 6))


@register('stationary', 'stochastic', 'stationary(P)', 'stationary distribution pi = pi*P',
          'stationary([[0.9, 0.1], [0.5, 0.5]])', '[0.833333333333333, 0.166666666666667]')
def f_stationary(P):
    M = _stochastic(P)
    n = M.rows
    pis = sp.symbols(f'p0:{n}')
    eqs = list(sp.Matrix([pis]) * M - sp.Matrix([pis])) + [sum(pis) - 1]
    sol = sp.solve(eqs, pis, dict=True)
    if not sol:
        raise CalcError('no stationary distribution found')
    if any(v.free_symbols for v in sol[0].values()) or len(sol[0]) < n:
        raise CalcError('the stationary distribution is not unique')
    return [sol[0][p] for p in pis]


@register('seed', 'stochastic', 'seed(n)', 'seed the random generator for reproducible results',
          'seed(1)', '1')
def f_seed(n):
    STATE.rng.seed(_int(n, 'seed'))
    return n


@register('random', 'stochastic', 'random()', 'random number in [0, 1)', None, None)
def f_random():
    return sp.Float(STATE.rng.random(), 15)


@register('randint', 'stochastic', 'randint(a, b)', 'random integer a..b', None, None)
def f_randint(a, b):
    a, b = _int(a, 'a'), _int(b, 'b')
    if a > b:
        raise CalcError('a must not exceed b')
    return STATE.rng.randint(a, b)


@register('mc_pi', 'stochastic', 'mc_pi(n=100000, seed=random)',
          'Monte Carlo estimate of pi from n random points', None, None)
def f_mc_pi(n=100_000, seed=None):
    n = _int(n, 'n', 1, 10 ** 7)
    rng = random.Random(_int(seed, 'seed')) if seed is not None else STATE.rng
    inside = sum(1 for _ in range(n) if rng.random() ** 2 + rng.random() ** 2 <= 1)
    return sp.Float(4 * inside / n, 15)


@register('mc_integrate', 'stochastic', 'mc_integrate(f, x, a, b, n=10000, seed=random)',
          'Monte Carlo integral with a standard error', None, None)
def f_mc_integrate(f, x, a, b, n=10_000, seed=None):
    f, x = _expr(f, 'f'), _symbol(x)
    a, b = _real(a, 'a'), _real(b, 'b')
    n = _int(n, 'n', 2, 200_000)
    rng = random.Random(_int(seed, 'seed')) if seed is not None else STATE.rng
    fa, fb = float(a), float(b)
    values = []
    for _ in range(n):
        v = _numeric_value(f, x, sp.Float(fa + (fb - fa) * rng.random()))
        if v is None:
            raise CalcError('f is not real everywhere on the interval')
        values.append(v)
    mean = math.fsum(values) / n
    var = math.fsum((v - mean) ** 2 for v in values) / (n - 1)
    width = fb - fa
    return Labeled([('estimate', sp.Float(width * mean, 15)),
                    ('std_error', sp.Float(width * math.sqrt(var / n), 6))])


# --- 6. Applied mathematics: numerical analysis ------------------------------------------------

@register('newton', 'numerical', 'newton(f, x, x0, n=8)', "Newton's method: list of iterates",
          'newton(x^2 - 2, x, 1, 4)',
          '[1, 1.5, 1.41666666666667, 1.41421568627451, 1.41421356237469]')
def f_newton(f, x, x0, n=8):
    f, x = _expr(f, 'f'), _symbol(x)
    df = sp.diff(f, x)
    v = _number(x0, 'x0')
    out = [v]
    for _ in range(_int(n, 'n', 1, 1000)):
        d = df.evalf(STATE.precision + 10, subs={x: v})
        if d == 0:
            raise CalcError('derivative is 0; choose another start value')
        v = sp.N(v - f.evalf(STATE.precision + 10, subs={x: v}) / d, STATE.precision + 10)
        out.append(sp.Float(v, STATE.precision))
    return out


@register('bisection', 'numerical', 'bisection(f, x, a, b)', 'root of f in a..b by bisection '
          '(f(a) and f(b) must have opposite signs)', 'bisection(x^3 - x - 2, x, 1, 2)',
          '1.52137970680457')
def f_bisection(f, x, a, b):
    f, x = _expr(f, 'f'), _symbol(x)
    with mpmath.workdps(STATE.precision + 10):
        lo, hi = _mp(a, 'a'), _mp(b, 'b')

        def F(v):
            r = f.evalf(STATE.precision + 10, subs={x: sp.Float(v)})
            if not r.is_real:
                raise CalcError('f must be real on the interval')
            return r

        flo, fhi = F(lo), F(hi)
        if flo == 0:
            return _f(lo)
        if fhi == 0:
            return _f(hi)
        if (flo > 0) == (fhi > 0):
            raise CalcError('f(a) and f(b) must have opposite signs')
        for _ in range(400):
            mid = (lo + hi) / 2
            fm = F(mid)
            if fm == 0:
                return _f(mid)
            if (fm > 0) == (flo > 0):
                lo, flo = mid, fm
            else:
                hi = mid
            if hi - lo < mpmath.mpf(10) ** (-(STATE.precision + 3)) * max(1, abs(mid)):
                break
        return _f((lo + hi) / 2)


@register('nroots', 'numerical', 'nroots(p, x)', 'numeric roots of a polynomial',
          'nroots(x^3 - 2x - 5, x)', None)
def f_nroots(p, x=None):
    p = _expr(p, 'polynomial')
    return sp.nroots(sp.Poly(p, _symbol(x) if x is not None else _free_var(p)), n=STATE.precision)


def _sample(f, x, v):
    r = f.subs(x, v)
    if not r.is_number or r.has(sp.zoo, sp.nan):
        raise CalcError(f'f is undefined at {sstr(v)}')
    return r


@register('trapezoid', 'numerical', 'trapezoid(f, x, a, b, n)', 'trapezoidal rule with n steps',
          'trapezoid(x^2, x, 0, 1, 4)', '11/32 = 0.34375')
def f_trapezoid(f, x, a, b, n):
    f, x = _expr(f, 'f'), _symbol(x)
    a, b, n = _real(a, 'a'), _real(b, 'b'), _int(n, 'n', 1, 100_000)
    h = (b - a) / n
    s = (_sample(f, x, a) + _sample(f, x, b)) / 2 + sp.Add(*[_sample(f, x, a + i * h)
                                                               for i in range(1, n)])
    return sp.nsimplify(h * s) if not (h * s).has(sp.Float) else h * s


@register('simpson', 'numerical', "simpson(f, x, a, b, n)", "Simpson's rule (n even)",
          'simpson(x^4, x, 0, 1, 4)', '77/384 ≈ 0.200520833333333')
def f_simpson(f, x, a, b, n):
    f, x = _expr(f, 'f'), _symbol(x)
    a, b, n = _real(a, 'a'), _real(b, 'b'), _int(n, 'n', 2, 100_000)
    if n % 2:
        raise CalcError("Simpson's rule needs an even n")
    h = (b - a) / n
    s = _sample(f, x, a) + _sample(f, x, b)
    s += sp.Add(*[(4 if i % 2 else 2) * _sample(f, x, a + i * h) for i in range(1, n)])
    return h * s / 3


@register('nderiv', 'numerical', 'nderiv(f, x, a, h=1e-6)', 'central difference derivative',
          'nderiv(sin(x), x, 0)', '0.999999999999833')
def f_nderiv(f, x, a, h=None):
    f, x = _expr(f, 'f'), _symbol(x)
    a = _real(a, 'a')
    h = sp.Rational(1, 10 ** 6) if h is None else _positive(h, 'h')
    return sp.N((f.subs(x, a + h) - f.subs(x, a - h)) / (2 * h), STATE.precision)


# --- optimization and linear programming --------------------------------------------------------

@register('minimize', 'optimization', 'minimize(f, x) / minimize(f, x, a, b)',
          'smallest value of f (on a..b) and where it occurs', 'minimize(x^2 - 4x + 7, x)',
          'min = 3, at = [2]')
def f_minimize(f, x=None, a=None, b=None):
    return _extremum(f, x, a, b, True)


@register('maximize', 'optimization', 'maximize(f, x) / maximize(f, x, a, b)',
          'largest value of f (on a..b) and where it occurs', 'maximize(x(4 - x), x, 0, 4)',
          'max = 4, at = [2]')
def f_maximize(f, x=None, a=None, b=None):
    return _extremum(f, x, a, b, False)


def _extremum(f, x, a, b, smallest):
    from sympy.calculus.util import maximum, minimum
    f = _expr(f, 'f')
    x = _symbol(x) if x is not None else _free_var(f)
    if (a is None) != (b is None):
        raise CalcError('give both a and b')
    dom = sp.S.Reals if a is None else sp.Interval(_real_or_inf(a), _real_or_inf(b))
    value = (minimum if smallest else maximum)(f, x, dom)
    label = 'min' if smallest else 'max'
    if value in (sp.oo, -sp.oo):
        return Labeled([(label, value)])
    at = sp.solveset(sp.Eq(f, value), x, dom)
    items = [(label, value)]
    if isinstance(at, sp.FiniteSet):
        items.append(('at', sorted(at, key=sp.default_sort_key)))
    else:
        items.append(('at', at))
    return Labeled(items)


@register('lagrange', 'optimization', 'lagrange(f, g, [x, y])',
          'candidates for extrema of f subject to g = 0 (Lagrange multipliers), with f values',
          'lagrange(x y, x + y - 10, [x, y])', '[([5, 5], 25)]')
def f_lagrange(f, g, variables):
    f = _expr(f, 'f')
    gs = [_expr(c, 'constraint') for c in _seq(g, 'constraints')] if isinstance(
        _unwrap(g), (list, tuple)) else [_expr(g, 'constraint')]
    vs = _symbols(variables)
    lams = sp.symbols(f'lambda0:{len(gs)}')
    eqs = [sp.diff(f, v) - sp.Add(*[l * sp.diff(c, v) for l, c in zip(lams, gs)]) for v in vs] + gs
    sols = sp.solve(eqs, list(vs) + list(lams), dict=True)
    out = []
    for s in sols:
        point = [s.get(v, v) for v in vs]
        if any(p.is_real is False for p in point):
            continue
        out.append((point, sp.simplify(f.subs(dict(zip(vs, point))))))
    return sorted(out, key=lambda t: sp.default_sort_key(t[1]))


def _lp_constraint(c, vs):
    c = _unwrap(c)
    if not isinstance(c, Relational):
        raise CalcError('constraints must be like x + y <= 4, x >= 0 or 2x + y == 6')
    expr = sp.expand(c.lhs - c.rhs)
    coeffs = []
    for v in vs:
        k = expr.coeff(v)
        if k.free_symbols:
            raise CalcError('constraints must be linear')
        coeffs.append(k)
    const = expr.subs({v: 0 for v in vs})
    if sp.expand(expr - sp.Add(*[k * v for k, v in zip(coeffs, vs)]) - const) != 0 or \
            const.free_symbols:
        raise CalcError('constraints must be linear')
    if isinstance(c, (sp.LessThan, sp.StrictLessThan)):
        return [(coeffs, -const, 'le')]
    if isinstance(c, (sp.GreaterThan, sp.StrictGreaterThan)):
        return [([-k for k in coeffs], const, 'le')]
    if isinstance(c, sp.Equality):
        return [(coeffs, -const, 'eq')]
    raise CalcError('constraints must use <=, >= or ==')


def _simplex(c, A, b, eq_rows):
    """Maximize c.z subject to A z (<= or ==) b, z >= 0 using exact two-phase simplex
    with Bland's rule. Returns (status, value, z)."""
    from fractions import Fraction
    m, n = len(A), len(c)
    slack = [i for i in range(m) if i not in eq_rows]
    ncols = n + len(slack)
    rows = []
    for i in range(m):
        row = [Fraction(v) for v in A[i]] + [Fraction(0)] * len(slack)
        if i in slack:
            row[n + slack.index(i)] = Fraction(1)
        rhs = Fraction(b[i])
        if rhs < 0:
            row = [-v for v in row]
            rhs = -rhs
        rows.append(row + [rhs])
    # Artificial variable for every row.
    total = ncols + m
    T = [rows[i][:ncols] + [Fraction(1 if j == i else 0) for j in range(m)] + [rows[i][-1]]
         for i in range(m)]
    basis = [ncols + i for i in range(m)]

    def run(cost, allowed):
        for _ in range(50_000):
            reduced = []
            for j in range(total):
                if j not in allowed:
                    reduced.append(None)
                    continue
                reduced.append(cost[j] - sum(cost[basis[i]] * T[i][j] for i in range(m)))
            enter = next((j for j in range(total) if reduced[j] is not None and reduced[j] > 0
                          and j not in basis), None)
            if enter is None:
                return 'optimal'
            ratios = [(T[i][-1] / T[i][enter], basis[i], i) for i in range(m) if T[i][enter] > 0]
            if not ratios:
                return 'unbounded'
            _, _, r = min(ratios)
            piv = T[r][enter]
            T[r] = [v / piv for v in T[r]]
            for i in range(m):
                if i != r and T[i][enter] != 0:
                    f = T[i][enter]
                    T[i] = [a - f * bb for a, bb in zip(T[i], T[r])]
            basis[r] = enter
        raise CalcError('linear program did not converge')

    phase1 = [Fraction(0)] * ncols + [Fraction(-1)] * m
    run(phase1, set(range(total)))
    if sum(T[i][-1] for i in range(m) if basis[i] >= ncols) > 0:
        return 'infeasible', None, None
    for i in range(m):
        if basis[i] >= ncols:
            j = next((j for j in range(ncols) if T[i][j] != 0), None)
            if j is not None:
                piv = T[i][j]
                T[i] = [v / piv for v in T[i]]
                for k in range(m):
                    if k != i and T[k][j] != 0:
                        f = T[k][j]
                        T[k] = [a - f * bb for a, bb in zip(T[k], T[i])]
                basis[i] = j
    cost = [Fraction(v) for v in c] + [Fraction(0)] * (total - n)
    status = run(cost, set(range(ncols)))
    if status != 'optimal':
        return status, None, None
    z = [Fraction(0)] * total
    for i in range(m):
        z[basis[i]] = T[i][-1]
    return 'optimal', sum(cv * zv for cv, zv in zip(c, z[:n])), z[:n]


def _to_fraction(v):
    from fractions import Fraction
    v = sp.nsimplify(v, rational=True)
    if not v.is_Rational:
        raise CalcError('linear programs need rational coefficients')
    return Fraction(int(v.p), int(v.q))


def _linprog(objective, constraints, maximize):
    obj = _expr(objective, 'objective')
    cons = _seq(constraints, 'constraints', 500)
    syms = set(obj.free_symbols)
    for c in cons:
        if isinstance(_unwrap(c), sp.Basic):
            syms |= _unwrap(c).free_symbols
    vs = sorted(syms, key=lambda s: s.name)
    if not vs or len(vs) > 50:
        raise CalcError('linear programs need 1 to 50 variables')
    rows = [r for c in cons for r in _lp_constraint(c, vs)]
    poly = sp.expand(obj)
    cobj = [poly.coeff(v) for v in vs]
    if any(k.free_symbols for k in cobj):
        raise CalcError('objective must be linear')
    const = poly.subs({v: 0 for v in vs})
    # Free variables: v = u - w with u, w >= 0.
    sign = 1 if maximize else -1
    c = [_to_fraction(sign * k) for k in cobj] + [_to_fraction(-sign * k) for k in cobj]
    A = [[_to_fraction(k) for k in coeffs] + [_to_fraction(-k) for k in coeffs]
         for coeffs, _, _ in rows]
    b = [_to_fraction(rhs) for _, rhs, _ in rows]
    eq_rows = {i for i, (_, _, kind) in enumerate(rows) if kind == 'eq'}
    status, value, z = _simplex(c, A, b, eq_rows)
    if status == 'infeasible':
        raise CalcError('the constraints have no solution (infeasible)')
    if status == 'unbounded':
        return Labeled([('max' if maximize else 'min', sp.oo if maximize else -sp.oo),
                        ('note', Text('unbounded'))])
    n = len(vs)
    point = [sp.Rational(z[i] - z[i + n]) for i in range(n)]
    best = sp.Rational(value) * sign + const
    return Labeled([('max' if maximize else 'min', best)] +
                   [(v.name, p) for v, p in zip(vs, point)])


@register('lp_max', 'optimization', 'lp_max(objective, [constraints])',
          'linear programming: maximize subject to linear constraints (exact simplex)',
          'lp_max(3x + 2y, [x + y <= 4, x + 3y <= 6, x >= 0, y >= 0])',
          'max = 12, x = 4, y = 0')
def f_lp_max(objective, constraints):
    return _linprog(objective, constraints, True)


@register('lp_min', 'optimization', 'lp_min(objective, [constraints])',
          'linear programming: minimize subject to linear constraints',
          'lp_min(2x + 3y, [x + y >= 4, x >= 1, y >= 0])', 'min = 8, x = 4, y = 0')
def f_lp_min(objective, constraints):
    return _linprog(objective, constraints, False)


@register('gradient_descent', 'optimization',
          'gradient_descent(f, [x, y], start, rate=0.1, steps=100)',
          'numeric gradient descent',
          'gradient_descent((x - 3)^2 + (y + 1)^2, [x, y], [0, 0], 0.25, 100)',
          'point = [3.0, -1.0], value = 0')
def f_gradient_descent(f, variables, start, rate=sp.Rational(1, 10) if sp else None, steps=100):
    f = _expr(f, 'f')
    vs = _symbols(variables)
    point = [sp.N(_real(v, 'start'), STATE.precision + 5) for v in _seq(start, 'start')]
    if len(point) != len(vs):
        raise CalcError('start needs one value per variable')
    rate = _positive(rate, 'rate')
    grad = [sp.diff(f, v) for v in vs]
    for _ in range(_int(steps, 'steps', 1, MAX_ITERATIONS)):
        sub = dict(zip(vs, point))
        g = [gi.evalf(STATE.precision + 5, subs=sub) for gi in grad]
        point = [p - rate * gi for p, gi in zip(point, g)]
    value = f.evalf(STATE.precision + 5, subs=dict(zip(vs, point)))
    clean = [sp.Float(p, STATE.precision) for p in point]
    v = sp.Float(value, STATE.precision)
    return Labeled([('point', clean), ('value', sp.Integer(0) if abs(v) < sp.Float(10) ** (
        -STATE.precision) else v)])


@register('eoq', 'decision', 'eoq(D, S, H)',
          'economic order quantity sqrt(2*D*S/H): demand D, order cost S, holding cost H',
          'eoq(1000, 50, 4)', '50*sqrt(10) ≈ 158.113883008419')
def f_eoq(D, S, H):
    return sp.sqrt(2 * _positive(D, 'D') * _positive(S, 'S') / _positive(H, 'H'))


# --- game theory, decision theory, queueing --------------------------------------------------

def _payoff(M, what='payoff matrix'):
    m = _matrix(M, what)
    for v in m:
        _real(v, what)
    return m


@register('pure_nash', 'decision', 'pure_nash(A, B)',
          'pure Nash equilibria [row, column] (0-based) of a bimatrix game',
          'pure_nash([[3, 0], [5, 1]], [[3, 5], [0, 1]])', '[[1, 1]]')
def f_pure_nash(A, B):
    A, B = _payoff(A, 'A'), _payoff(B, 'B')
    if A.shape != B.shape:
        raise CalcError('A and B must have the same shape')
    out = []
    for i in range(A.rows):
        for j in range(A.cols):
            if all((A[i, j] >= A[k, j]) == sp.true for k in range(A.rows)) and \
                    all((B[i, j] >= B[i, k]) == sp.true for k in range(A.cols)):
                out.append([i, j])
    return out


@register('zero_sum', 'decision', 'zero_sum(A)',
          'value and optimal mixed strategies of a zero-sum game (row player maximizes)',
          'zero_sum([[1, -1], [-1, 1]])', 'value = 0, row = [1/2, 1/2], column = [1/2, 1/2]')
def f_zero_sum(A):
    A = _payoff(A)
    m, n = A.shape
    ps = sp.symbols(f'p0:{m}')
    v = sp.Symbol('v')
    cons = [sp.Ge(sp.Add(*[ps[i] * A[i, j] for i in range(m)]), v) for j in range(n)]
    cons += [sp.Eq(sp.Add(*ps), 1)] + [sp.Ge(p, 0) for p in ps]
    row = _linprog(v, cons, True)
    qs = sp.symbols(f'q0:{n}')
    w = sp.Symbol('w')
    cons2 = [sp.Le(sp.Add(*[qs[j] * A[i, j] for j in range(n)]), w) for i in range(m)]
    cons2 += [sp.Eq(sp.Add(*qs), 1)] + [sp.Ge(q, 0) for q in qs]
    col = _linprog(w, cons2, False)
    return Labeled([('value', row['max']), ('row', [row[p.name] for p in ps]),
                    ('column', [col[q.name] for q in qs])])


@register('ev', 'decision', 'ev(values, probabilities)', 'expected value',
          'ev([100, -50], [0.3, 0.7])',
          '-5')
def f_ev(values, probs):
    v, p = _numbers(values, 'values'), [_prob(x) for x in _seq(probs, 'probabilities')]
    if len(v) != len(p):
        raise CalcError('values and probabilities must have the same length')
    if sp.simplify(sp.Add(*p) - 1) != 0:
        raise CalcError('probabilities must sum to 1')
    return sp.Add(*[a * b for a, b in zip(v, p)])


def _decision(M):
    m = _payoff(M, 'decision matrix (rows = alternatives, columns = states)')
    return m, [list(m.row(i)) for i in range(m.rows)]


def _best(scores, smallest=False):
    pick = min if smallest else max
    best = pick(scores, key=lambda s: s.evalf(30))
    return scores.index(best), best


@register('maximin', 'decision', 'maximin(M)', 'pessimistic choice: best worst case (row 0-based)',
          'maximin([[3, 1], [2, 2]])', 'row = 1, value = 2')
def f_maximin(M):
    _, rows = _decision(M)
    i, v = _best([sp.Min(*r) for r in rows])
    return Labeled([('row', i), ('value', v)])


@register('maximax', 'decision', 'maximax(M)', 'optimistic choice: best best case',
          'maximax([[3, 1], [2, 2]])', 'row = 0, value = 3')
def f_maximax(M):
    _, rows = _decision(M)
    i, v = _best([sp.Max(*r) for r in rows])
    return Labeled([('row', i), ('value', v)])


@register('minimax_regret', 'decision', 'minimax_regret(M)', 'choice with the smallest maximum '
          'regret', 'minimax_regret([[3, 1], [2, 2]])', 'row = 0, regret = 1')
def f_minimax_regret(M):
    m, rows = _decision(M)
    best_col = [sp.Max(*m.col(j)) for j in range(m.cols)]
    regrets = [sp.Max(*[best_col[j] - r[j] for j in range(m.cols)]) for r in rows]
    i, v = _best(regrets, smallest=True)
    return Labeled([('row', i), ('regret', v)])


@register('hurwicz', 'decision', 'hurwicz(M, alpha)', 'alpha*best + (1 - alpha)*worst per row',
          'hurwicz([[3, 1], [2, 2]], 0.6)', 'row = 0, value = 2.2')
def f_hurwicz(M, alpha):
    _, rows = _decision(M)
    a = _prob(alpha, 'alpha')
    i, v = _best([a * sp.Max(*r) + (1 - a) * sp.Min(*r) for r in rows])
    return Labeled([('row', i), ('value', v)])


@register('laplace_criterion', 'decision', 'laplace_criterion(M)',
          'choice with the best average over equally likely states',
          'laplace_criterion([[3, 1], [2, 2.5]])', 'row = 1, value = 2.25')
def f_laplace_criterion(M):
    _, rows = _decision(M)
    i, v = _best([sp.Add(*r) / len(r) for r in rows])
    return Labeled([('row', i), ('value', v)])


@register('mm1', 'decision', 'mm1(lam, mu)', 'M/M/1 queue: utilization, P0, L, Lq, W, Wq',
          'mm1(2, 3)', 'rho = 2/3 ≈ 0.666666666666667, P0 = 1/3 ≈ 0.333333333333333, L = 2, '
          'Lq = 4/3 ≈ 1.33333333333333, W = 1, Wq = 2/3 ≈ 0.666666666666667')
def f_mm1(lam, mu):
    lam, mu = _positive(lam, 'lam'), _positive(mu, 'mu')
    rho = lam / mu
    if (rho >= 1) == sp.true:
        raise CalcError('the queue is unstable (lam >= mu)')
    L = rho / (1 - rho)
    return Labeled([('rho', rho), ('P0', 1 - rho), ('L', L), ('Lq', rho * L), ('W', L / lam),
                    ('Wq', rho * L / lam)])


@register('mmc', 'decision', 'mmc(lam, mu, c)',
          'M/M/c queue (Erlang C): utilization, P(wait), Lq, Wq, W, L', 'mmc(2, 3, 1)',
          'rho = 2/3 ≈ 0.666666666666667, P_wait = 2/3 ≈ 0.666666666666667, '
          'Lq = 4/3 ≈ 1.33333333333333, Wq = 2/3 ≈ 0.666666666666667, W = 1, L = 2')
def f_mmc(lam, mu, c):
    lam, mu = _positive(lam, 'lam'), _positive(mu, 'mu')
    c = _int(c, 'c', 1, 1000)
    a = lam / mu
    rho = a / c
    if (rho >= 1) == sp.true:
        raise CalcError('the queue is unstable (lam >= c*mu)')
    s = sp.Add(*[a ** k / sp.factorial(k) for k in range(c)])
    top = a ** c / (sp.factorial(c) * (1 - rho))
    pw = sp.simplify(top / (s + top))
    Lq = sp.simplify(pw * rho / (1 - rho))
    Wq = Lq / lam
    return Labeled([('rho', rho), ('P_wait', pw), ('Lq', Lq), ('Wq', Wq), ('W', Wq + 1 / mu),
                    ('L', Lq + a)])


# --- control theory --------------------------------------------------------------------------

def _tf(G, s):
    G = sp.together(_expr(G, 'transfer function'))
    s = _symbol(s, 's')
    num, den = sp.fraction(G)
    return sp.Poly(num, s), sp.Poly(den, s)


def _root_list(poly):
    roots = sp.roots(poly)
    if sum(roots.values()) != poly.degree():
        return list(sp.Poly(poly).nroots(n=STATE.precision))
    out = []
    for r, k in roots.items():
        out += [r] * k
    return sorted(out, key=lambda v: (sp.re(v).evalf(), sp.im(v).evalf()))


@register('poles', 'control', 'poles(G, s)', 'poles of a transfer function',
          'poles((s + 1)/(s^2 + 3s + 2), s)', '[-2, -1]')
def f_poles(G, s):
    return _root_list(_tf(G, s)[1])


@register('zeros', 'control', 'zeros(G, s) / zeros(m, n)',
          'zeros of a transfer function, or an m x n zero matrix',
          'zeros((s + 1)/(s^2 + 3s + 2), s)', '[-1]')
def f_zeros(a, b=None):
    if b is not None and isinstance(_unwrap(b), sp.Symbol):
        return _root_list(_tf(a, b)[0])
    m = _int(a, 'rows', 1, MAX_MATRIX_DIM)
    n = m if b is None else _int(b, 'columns', 1, MAX_MATRIX_DIM)
    return sp.ImmutableMatrix(sp.zeros(m, n))


@register('is_stable', 'control', 'is_stable(G, s)', 'true if all poles have negative real part',
          'is_stable(1/(s^2 + 2s + 5), s)', 'true')
def f_is_stable(G, s):
    poles = f_poles(G, s)
    return all((sp.re(sp.N(p)) < 0) == sp.true for p in poles)


@register('step_response', 'control', 'step_response(G, s, t)', 'output for a unit step input',
          'step_response(1/(s + 1), s, t)', '(1 - exp(-t))*Heaviside(t)')
def f_step_response(G, s, t):
    r = sp.inverse_laplace_transform(_expr(G, 'G') / _symbol(s, 's'), _symbol(s, 's'),
                                     _symbol(t, 't'))
    return sp.factor_terms(sp.expand(r))


@register('impulse_response', 'control', 'impulse_response(G, s, t)', 'output for a unit impulse',
          'impulse_response(1/(s + 2), s, t)', 'exp(-2*t)*Heaviside(t)')
def f_impulse_response(G, s, t):
    return sp.inverse_laplace_transform(_expr(G, 'G'), _symbol(s, 's'), _symbol(t, 't'))


@register('dc_gain', 'control', 'dc_gain(G, s)', 'steady-state gain G(0)', 'dc_gain(5/(s + 2), s)',
          '5/2 = 2.5')
def f_dc_gain(G, s):
    return sp.limit(_expr(G, 'G'), _symbol(s, 's'), 0)


@register('feedback', 'control', 'feedback(G, H=1)', 'closed loop G/(1 + G*H)',
          'feedback(1/(s + 1), 1)', '1/(s + 2)')
def f_feedback(G, H=1):
    G, H = _expr(G, 'G'), _expr(H, 'H')
    return sp.cancel(G / (1 + G * H))


@register('routh', 'control', 'routh(p, s)',
          'Routh-Hurwitz array; sign changes in the first column = roots with Re > 0',
          'routh(s^3 + 2s^2 + 3s + 10, s)',
          's^3 | 1  3\ns^2 | 2  10\ns^1 | -2  0\ns^0 | 10  0\n'
          'sign changes: 2 (2 roots with Re > 0)')
def f_routh(p, s):
    s = _symbol(s, 's')
    coeffs = sp.Poly(_expr(p, 'polynomial'), s).all_coeffs()
    n = len(coeffs) - 1
    if n < 1:
        raise CalcError('polynomial must have degree >= 1')
    eps = sp.Symbol('epsilon', positive=True)
    width = (n + 2) // 2
    rows = [coeffs[0::2] + [0] * (width - len(coeffs[0::2])),
            coeffs[1::2] + [0] * (width - len(coeffs[1::2]))]
    rows = [[sp.sympify(v) for v in r] for r in rows]
    for k in range(2, n + 1):
        above, prev = rows[-2], rows[-1]
        if all(v == 0 for v in prev):
            order = n - k + 1
            prev = [sp.sympify(v * (order - 2 * i)) for i, v in enumerate(above)]
            rows[-1] = prev
        if prev[0] == 0:
            prev[0] = eps
        new = [sp.simplify((prev[0] * above[i + 1] - above[0] * prev[i + 1]) / prev[0])
               if i + 1 < width else sp.Integer(0) for i in range(width)]
        rows.append(new)
    firsts = [sp.limit(r[0], eps, 0, '+') if r[0].has(eps) else r[0] for r in rows]
    signs = [sp.sign(v) if v != 0 else sp.sign(sp.limit(r[0] / eps, eps, 0, '+'))
             for v, r in zip(firsts, rows)]
    changes = sum(1 for a, b in zip(signs, signs[1:]) if a * b < 0)
    lines = [f's^{n - i} | ' + '  '.join(sstr(v) for v in r) for i, r in enumerate(rows)]
    plural = 's' if changes != 1 else ''
    lines.append(f'sign changes: {changes} ({changes} root{plural} with Re > 0)')
    return Text('\n'.join(lines))


# --- information theory and coding theory ----------------------------------------------------

def _distribution(p, what='distribution'):
    vals = [_nonneg(v, what) for v in _seq(p, what)]
    total = sp.Add(*vals)
    if total.is_zero:
        raise CalcError(f'{what} is all zero')
    return [v / total for v in vals]


def _log2(v):
    return sp.log(v, 2)


@register('entropy', 'information', 'entropy(p) / entropy(counts)',
          'Shannon entropy in bits (counts are normalized)', 'entropy([1/2, 1/4, 1/4])',
          '3/2 = 1.5')
def f_entropy(p):
    ps = _distribution(p)
    return sp.nsimplify(sp.simplify(-sp.Add(*[q * _log2(q) for q in ps if not q.is_zero])))


@register('binary_entropy', 'information', 'binary_entropy(p)', 'H(p) for a yes/no event, bits',
          'binary_entropy(1/2)', '1')
def f_binary_entropy(p):
    return f_entropy([_prob(p), 1 - _prob(p)])


@register('self_info', 'information', 'self_info(p)', 'information content -log2(p) in bits',
          'self_info(1/8)', '3')
def f_self_info(p):
    p = _prob(p)
    if p.is_zero:
        return sp.oo
    return sp.simplify(-_log2(p))


@register('cross_entropy', 'information', 'cross_entropy(p, q)', 'cross entropy in bits',
          'cross_entropy([1/2, 1/2], [1/4, 3/4])', None)
def f_cross_entropy(p, q):
    ps, qs = _distribution(p, 'p'), _distribution(q, 'q')
    if len(ps) != len(qs):
        raise CalcError('p and q must have the same length')
    if any(a > 0 and b.is_zero for a, b in zip(ps, qs)):
        return sp.oo
    return sp.simplify(-sp.Add(*[a * _log2(b) for a, b in zip(ps, qs) if not a.is_zero]))


@register('kl_div', 'information', 'kl_div(p, q)', 'Kullback-Leibler divergence D(p||q) in bits',
          'kl_div([1/2, 1/2], [1/4, 3/4])', None)
def f_kl_div(p, q):
    ps, qs = _distribution(p, 'p'), _distribution(q, 'q')
    if len(ps) != len(qs):
        raise CalcError('p and q must have the same length')
    if any(a > 0 and b.is_zero for a, b in zip(ps, qs)):
        return sp.oo
    return sp.simplify(sp.Add(*[a * _log2(a / b) for a, b in zip(ps, qs) if not a.is_zero]))


@register('mutual_info', 'information', 'mutual_info(joint)',
          'mutual information in bits from a joint probability (or count) table',
          'mutual_info([[1/2, 0], [0, 1/2]])', '1')
def f_mutual_info(joint):
    M = _matrix(joint, 'joint table')
    total = sum(M)
    if total == 0:
        raise CalcError('table is all zero')
    P = M / total
    rows = [sum(P.row(i)) for i in range(P.rows)]
    cols = [sum(P.col(j)) for j in range(P.cols)]
    return sp.nsimplify(sp.simplify(sp.Add(*[P[i, j] * _log2(P[i, j] / (rows[i] * cols[j]))
                                             for i in range(P.rows) for j in range(P.cols)
                                             if P[i, j] != 0])))


@register('bsc_capacity', 'information', 'bsc_capacity(p)',
          'capacity of a binary symmetric channel 1 - H(p), bits per use', 'bsc_capacity(0)', '1')
def f_bsc_capacity(p):
    return sp.simplify(1 - f_binary_entropy(p))


def _bits(v, n=None, what='bits'):
    bits = [_int(b, what, 0, 1) for b in _seq(v, what)]
    if n is not None and len(bits) != n:
        raise CalcError(f'{what} must have {n} bits')
    return bits


@register('hamming_distance', 'information', 'hamming_distance(a, b)',
          'number of differing positions (lists) or bits (integers)',
          'hamming_distance(0b1011, 0b1001)', '1')
def f_hamming_distance(a, b):
    a, b = _unwrap(a), _unwrap(b)
    if _is_int(a) and _is_int(b):
        if a < 0 or b < 0:
            raise CalcError('integers must not be negative')
        return bin(int(a) ^ int(b)).count('1')
    x, y = _seq(a, 'a'), _seq(b, 'b')
    if len(x) != len(y):
        raise CalcError('a and b must have the same length')
    return sum(1 for u, v in zip(x, y) if u != v)


@register('parity', 'information', 'parity(bits)', 'even parity bit (sum mod 2)',
          'parity([1, 0, 1, 1])', '1')
def f_parity(bits):
    return sum(_bits(bits)) % 2


@register('hamming_encode', 'information', 'hamming_encode([d1, d2, d3, d4])',
          'Hamming(7,4) codeword [p1, p2, d1, p3, d2, d3, d4]', 'hamming_encode([1, 0, 1, 1])',
          '[0, 1, 1, 0, 0, 1, 1]')
def f_hamming_encode(data):
    d1, d2, d3, d4 = _bits(data, 4, 'data')
    p1 = (d1 + d2 + d4) % 2
    p2 = (d1 + d3 + d4) % 2
    p3 = (d2 + d3 + d4) % 2
    return [p1, p2, d1, p3, d2, d3, d4]


@register('hamming_decode', 'information', 'hamming_decode(codeword)',
          'decode Hamming(7,4), correcting one flipped bit',
          'hamming_decode([0, 1, 1, 0, 1, 1, 1])', 'data = [1, 0, 1, 1], error_position = 5')
def f_hamming_decode(code):
    c = _bits(code, 7, 'codeword')
    s1 = (c[0] + c[2] + c[4] + c[6]) % 2
    s2 = (c[1] + c[2] + c[5] + c[6]) % 2
    s3 = (c[3] + c[4] + c[5] + c[6]) % 2
    pos = s1 + 2 * s2 + 4 * s3
    if pos:
        c[pos - 1] ^= 1
    return Labeled([('data', [c[2], c[4], c[5], c[6]]), ('error_position', pos)])


# --- financial and actuarial mathematics ------------------------------------------------------

def _rate(r):
    r = _real(r, 'rate')
    if (r <= -1) == sp.true:
        raise CalcError('rate must be greater than -100%')
    return r


@register('fv', 'finance', 'fv(rate, n, pmt=0, pv=0)',
          'future value of pv plus a payment pmt at the end of each period',
          'fv(5%, 10, 100)', '1257.78925355488')
def f_fv(rate, n, pmt=0, pv=0):
    r, n = _rate(rate), _expr(n, 'n')
    pmt, pv = _expr(pmt, 'pmt'), _expr(pv, 'pv')
    growth = (1 + r) ** n
    annuity = pmt * n if r.is_zero else pmt * (growth - 1) / r
    return _money(pv * growth + annuity)


def _money(v):
    """Amounts of money are shown as decimals unless they are whole numbers."""
    if v.is_Integer or not v.is_number:
        return v
    return _float(v)


@register('pv', 'finance', 'pv(rate, n, pmt=0, fv=0)',
          'present value of payments and a final amount',
          'pv(5%, 10, 0, 1000)', '613.913253540759')
def f_pv(rate, n, pmt=0, fv=0):
    r, n = _rate(rate), _expr(n, 'n')
    pmt, fv = _expr(pmt, 'pmt'), _expr(fv, 'fv')
    disc = (1 + r) ** (-n)
    annuity = pmt * n if r.is_zero else pmt * (1 - disc) / r
    return _money(fv * disc + annuity)


@register('pmt', 'finance', 'pmt(rate, n, pv, fv=0)',
          'payment per period that repays the loan pv in n periods (annuity loan)',
          'pmt(0.5%, 120, 100000)', '1110.20501941649')
def f_pmt(rate, n, pv, fv=0):
    r, n = _rate(rate), _expr(n, 'n')
    pv, fv = _expr(pv, 'pv'), _expr(fv, 'fv')
    if r.is_zero:
        return _money((pv - fv) / n)
    growth = (1 + r) ** n
    return _money((pv * growth - fv) * r / (growth - 1))


@register('npv', 'finance', 'npv(rate, cashflows)', 'net present value, first cash flow at time 0',
          'npv(10%, [-1000, 500, 500, 500])', '243.425995492111')
def f_npv(rate, cashflows):
    r = _rate(rate)
    cf = _numbers(cashflows, 'cash flows')
    return _money(sp.Add(*[c / (1 + r) ** t for t, c in enumerate(cf)]))


@register('irr', 'finance', 'irr(cashflows)', 'internal rate of return (rate where NPV = 0)',
          'irr([-1000, 500, 500, 500])', '23.3751928528259%')
def f_irr(cashflows):
    cf = _reals(cashflows, 'cash flows', 2)
    if len(cf) > 200:
        raise CalcError('at most 200 cash flows')
    v = sp.Symbol('v')
    poly = sp.Poly(sp.Add(*[c * v ** t for t, c in enumerate(cf)]), v)
    rates = []
    for root in poly.nroots(n=STATE.precision + 5):
        if abs(sp.im(root)) < 1e-12 and sp.re(root) > 0:
            rates.append(1 / sp.re(root) - 1)
    rates = sorted({sp.Float(x, STATE.precision) for x in rates if x > -1})
    if not rates:
        raise CalcError('no internal rate of return exists')
    if len(rates) > 1:
        return [Percent(x) for x in rates]
    return Percent(rates[0])


@register('cagr', 'finance', 'cagr(start, end, years)', 'compound annual growth rate',
          'cagr(100, 200, 5)', '14.8698354997035%')
def f_cagr(start, end, years):
    a, b, n = _positive(start, 'start'), _nonneg(end, 'end'), _positive(years, 'years')
    return Percent(_float((b / a) ** (1 / n) - 1, STATE.precision + 3))


@register('effective_rate', 'finance', 'effective_rate(nominal, k)',
          'effective annual rate of a nominal rate compounded k times a year',
          'effective_rate(12%, 12)', '12.682503013197%')
def f_effective_rate(nominal, k):
    r, k = _rate(nominal), _int(k, 'k', 1, 10 ** 6)
    return Percent(_float((1 + r / k) ** k - 1, STATE.precision + 3))


@register('real_rate', 'finance', 'real_rate(nominal, inflation)', 'inflation-adjusted rate',
          'real_rate(5%, 2%)', '2.94117647058824%')
def f_real_rate(nominal, inflation):
    return Percent(_float((1 + _rate(nominal)) / (1 + _rate(inflation)) - 1,
                            STATE.precision + 3))


@register('amortization', 'finance', 'amortization(P, rate, n)',
          'annuity loan payment plan: payment, interest, principal and balance per period',
          'amortization(1000, 10%, 2)',
          'period  payment  interest  principal  balance\n'
          '1       576.19   100.00    476.19     523.81\n'
          '2       576.19   52.38     523.81     0.00')
def f_amortization(P, rate, n):
    n = _int(n, 'n', 1, 1200)
    r = _rate(rate)
    P = _positive(P, 'P')
    pay = f_pmt(r, n, P)
    rows = [('period', 'payment', 'interest', 'principal', 'balance')]
    balance = P
    for k in range(1, n + 1):
        interest = balance * r
        principal = pay - interest
        balance = balance - principal
        shown_balance = float(balance)
        if abs(shown_balance) < 5e-3:
            shown_balance = 0.0  # avoid '-0.00' from rounding in the last period
        rows.append((str(k), f'{float(pay):.2f}', f'{float(interest):.2f}',
                     f'{float(principal):.2f}', f'{shown_balance:.2f}'))
    widths = [max(len(r[i]) for r in rows) for i in range(5)]
    return Text('\n'.join('  '.join(c.ljust(w) for c, w in zip(r, widths)).rstrip() for r in rows))


@register('annuity_pv', 'finance', 'annuity_pv(pmt, rate, n, due=false)',
          'present value of n payments (at period end, or start if due)',
          'annuity_pv(100, 5%, 3)', '272.324802937048')
def f_annuity_pv(pmt, rate, n, due=False):
    v = f_pv(rate, n, pmt)
    return _money(v * (1 + _rate(rate))) if _bool(due) else v


@register('net_premium', 'finance', 'net_premium(p, amount, rate=0)',
          'single net premium: probability of a claim times the discounted amount',
          'net_premium(0.002, 500000, 3%)', '970.873786407767')
def f_net_premium(p, amount, rate=0):
    return _money(_prob(p) * _expr(amount, 'amount') / (1 + _rate(rate)))


@register('expected_loss', 'finance', 'expected_loss(probabilities, losses)',
          'expected loss sum p_i * L_i', 'expected_loss([0.01, 0.001], [10000, 200000])', '300')
def f_expected_loss(probs, losses):
    p = [_prob(x) for x in _seq(probs, 'probabilities')]
    L = _numbers(losses, 'losses')
    if len(p) != len(L):
        raise CalcError('probabilities and losses must have the same length')
    return sp.Add(*[a * b for a, b in zip(p, L)])


# --- modelling, biology, economics --------------------------------------------------------------

@register('exp_growth', 'models', 'exp_growth(N0, k, t)', 'exponential model N0*e^(k*t)',
          'exp_growth(100, log(2), 3)', '800')
def f_exp_growth(N0, k, t):
    return sp.simplify(_expr(N0, 'N0') * sp.exp(_expr(k, 'k') * _expr(t, 't')))


@register('logistic', 'models', 'logistic(K, N0, r, t)',
          'logistic growth K/(1 + (K - N0)/N0 * e^(-r*t))', 'logistic(1000, 10, 0, 5)', '10')
def f_logistic(K, N0, r, t):
    K, N0 = _expr(K, 'K'), _expr(N0, 'N0')
    if N0.is_zero:
        return sp.Integer(0)
    return K / (1 + (K - N0) / N0 * sp.exp(-_expr(r, 'r') * _expr(t, 't')))


@register('half_life', 'models', 'half_life(N0, T, t)', 'amount left after time t with '
          'half-life T', 'half_life(80, 5, 15)', '10')
def f_half_life(N0, T, t):
    return _expr(N0, 'N0') * sp.Rational(1, 2) ** (_expr(t, 't') / _positive(T, 'T'))


@register('doubling_time', 'models', 'doubling_time(k)',
          'doubling time log(2)/k for growth e^(k*t)',
          'doubling_time(0.07)', '9.90210257942779')
def f_doubling_time(k):
    return sp.log(2) / _positive(k, 'k')


@register('lotka_volterra', 'models', 'lotka_volterra(a, b, c, d)',
          "equilibria of x' = a*x - b*x*y, y' = d*x*y - c*y (prey x, predators y)",
          'lotka_volterra(1, 0.5, 0.75, 0.25)', 'trivial = [0, 0], coexistence = [3, 2]')
def f_lotka_volterra(a, b, c, d):
    a, b, c, d = (_positive(v) for v in (a, b, c, d))
    return Labeled([('trivial', [0, 0]), ('coexistence', [c / d, a / b])])


@register('hardy_weinberg', 'models', 'hardy_weinberg(p)',
          'genotype frequencies AA = p^2, Aa = 2pq, aa = q^2', 'hardy_weinberg(0.7)',
          'AA = 0.49, Aa = 0.42, aa = 0.09')
def f_hardy_weinberg(p):
    p = _prob(p)
    q = 1 - p
    return Labeled([('AA', p ** 2), ('Aa', 2 * p * q), ('aa', q ** 2)])


@register('r0', 'models', 'r0(beta, gamma)', 'basic reproduction number beta/gamma (SIR model)',
          'r0(0.3, 0.1)', '3')
def f_r0(beta, gamma):
    return _positive(beta, 'beta') / _positive(gamma, 'gamma')


@register('herd_immunity', 'models', 'herd_immunity(R0)', 'immune share needed: 1 - 1/R0',
          'herd_immunity(4)', '75%')
def f_herd_immunity(R0):
    R0 = _positive(R0, 'R0')
    if (R0 <= 1) == sp.true:
        return Percent(sp.Integer(0))
    return Percent(1 - 1 / R0)


@register('elasticity', 'models', 'elasticity(f, p) / elasticity(f, p, at)',
          'price elasticity (dQ/dp)*(p/Q)', 'elasticity(100 - 2p, p, 20)',
          '-2/3 ≈ -0.666666666666667')
def f_elasticity(f, p, at=None):
    f, p = _expr(f, 'f'), _symbol(p)
    e = sp.simplify(sp.diff(f, p) * p / f)
    return sp.simplify(e.subs(p, _expr(at, 'at'))) if at is not None else e


@register('equilibrium', 'models', 'equilibrium(demand, supply, p)',
          'market equilibrium where demand = supply', 'equilibrium(100 - 2p, 20 + 2p, p)',
          'price = 20, quantity = 60')
def f_equilibrium(demand, supply, p):
    D, S, p = _expr(demand, 'demand'), _expr(supply, 'supply'), _symbol(p)
    sols = [s for s in sp.solve(sp.Eq(D, S), p) if s.is_real is not False]
    pos = [s for s in sols if (s >= 0) == sp.true] or sols
    if not pos:
        raise CalcError('no equilibrium')
    price = pos[0]
    return Labeled([('price', price), ('quantity', sp.simplify(D.subs(p, price)))])


@register('marginal', 'models', 'marginal(f, x)', 'marginal function (derivative)',
          'marginal(5q^2 + 100, q)', '10*q')
def f_marginal(f, x):
    return sp.diff(_expr(f, 'f'), _symbol(x))


# --- 7. Computer science mathematics: binary and modular arithmetic -----------------------------

def _nonneg_int(n, what='n'):
    return _int(n, what, 0)


@register('bin', 'binary', 'bin(n)', 'binary representation', 'bin(10)', '0b1010')
def f_bin(n):
    return Text(bin(_big_int(n, bits=100_000)))


@register('oct', 'binary', 'oct(n)', 'octal representation', 'oct(64)', '0o100')
def f_oct(n):
    return Text(oct(_big_int(n, bits=100_000)))


@register('hex', 'binary', 'hex(n)', 'hexadecimal representation', 'hex(255)', '0xff')
def f_hex(n):
    return Text(hex(_big_int(n, bits=100_000)))


_DIGITS36 = '0123456789abcdefghijklmnopqrstuvwxyz'


@register('base', 'binary', 'base(n, b)', 'n written in base b (2-36)', 'base(255, 16)', 'ff')
def f_base(n, b):
    n, b = _big_int(n, bits=100_000), _int(b, 'base', 2, 36)
    if n == 0:
        return Text('0')
    sign, n = ('-', -n) if n < 0 else ('', n)
    out = []
    while n:
        n, d = divmod(n, b)
        out.append(_DIGITS36[d])
    return Text(sign + ''.join(reversed(out)))


@register('from_base', 'binary', 'from_base("digits", b)', 'read a number written in base b',
          'from_base("ff", 16)', '255', strings=True)
def f_from_base(s, b):
    if not isinstance(s, str):
        raise CalcError('write the digits in quotes, e.g. from_base("ff", 16)')
    b = _int(b, 'base', 2, 36)
    text = s.strip().lower()
    if not re.fullmatch(r'-?[0-9a-z]+', text):
        raise CalcError('digits may only contain 0-9 and a-z')
    try:
        return int(text, b)
    except ValueError:
        raise CalcError(f'{s!r} is not a valid base-{b} number') from None


@register('popcount', 'binary', 'popcount(n)', 'number of 1 bits', 'popcount(0b1011)', '3')
def f_popcount(n):
    return bin(_nonneg_int(n)).count('1')


@register('bitlen', 'binary', 'bitlen(n)', 'number of bits needed for |n|', 'bitlen(255)', '8')
def f_bitlen(n):
    return abs(_big_int(n, bits=100_000)).bit_length()


@register('twos', 'binary', 'twos(n, bits)', "n in two's complement with the given width",
          'twos(-5, 8)', '11111011')
def f_twos(n, bits):
    n, bits = _int(n, 'n'), _int(bits, 'bits', 1, 4096)
    if not -(1 << (bits - 1)) <= n < (1 << bits):
        raise CalcError(f'{n} does not fit in {bits} bits')
    return Text(format(n & ((1 << bits) - 1), f'0{bits}b'))


@register('bitand', 'binary', 'bitand(a, b)', 'bitwise AND (also a & b)', 'bitand(12, 10)', '8')
def f_bitand(a, b):
    return _int(a, 'a') & _int(b, 'b')


@register('bitor', 'binary', 'bitor(a, b)', 'bitwise OR (also a | b)', 'bitor(12, 10)', '14')
def f_bitor(a, b):
    return _int(a, 'a') | _int(b, 'b')


@register('bitnot', 'binary', 'bitnot(n, bits)', 'flip the lowest bits of n', 'bitnot(5, 4)', '10')
def f_bitnot(n, bits):
    bits = _int(bits, 'bits', 1, 4096)
    return ~_nonneg_int(n) & ((1 << bits) - 1)


@register('shl', 'binary', 'shl(n, k)', 'shift left (also n << k)', 'shl(3, 4)', '48')
def f_shl(n, k):
    return binop(ast.LShift(), sp.Integer(_int(n, 'n')), sp.Integer(_int(k, 'k', 0)))


@register('shr', 'binary', 'shr(n, k)', 'shift right (also n >> k)', 'shr(48, 4)', '3')
def f_shr(n, k):
    return _int(n, 'n') >> _int(k, 'k', 0)


# --- cryptography and cryptanalysis (educational) ------------------------------------------------

@register('rsa_keygen', 'crypto', 'rsa_keygen(p, q, e=65537)',
          'textbook RSA key from primes p, q: n, phi, e, d (not for real use)',
          'rsa_keygen(61, 53, 17)', 'n = 3233, phi = 3120, e = 17, d = 2753')
def f_rsa_keygen(p, q, e=65537):
    p, q, e = _big_int(p, 'p'), _big_int(q, 'q'), _int(e, 'e', 3)
    if p == q or not (sp.isprime(p) and sp.isprime(q)):
        raise CalcError('p and q must be two different primes')
    n, phi = p * q, (p - 1) * (q - 1)
    if math.gcd(e, phi) != 1 or e >= phi:
        raise CalcError('e must be coprime to phi and smaller than phi')
    return Labeled([('n', n), ('phi', phi), ('e', e), ('d', pow(e, -1, phi))])


@register('rsa_encrypt', 'crypto', 'rsa_encrypt(m, e, n)', 'textbook RSA: m^e mod n',
          'rsa_encrypt(65, 17, 3233)', '2790')
def f_rsa_encrypt(m, e, n):
    m, n = _int(m, 'm', 0), _big_int(n, 'n')
    if m >= n:
        raise CalcError('m must be smaller than n')
    return pow(m, _big_int(e, 'e'), n)


@register('rsa_decrypt', 'crypto', 'rsa_decrypt(c, d, n)', 'textbook RSA: c^d mod n',
          'rsa_decrypt(2790, 2753, 3233)', '65')
def f_rsa_decrypt(c, d, n):
    return pow(_int(c, 'c', 0), _big_int(d, 'd'), _big_int(n, 'n'))


@register('diffie_hellman', 'crypto', 'diffie_hellman(p, g, a, b)',
          'Diffie-Hellman: public values A, B and the shared secret (not for real use)',
          'diffie_hellman(23, 5, 6, 15)', 'A = 8, B = 19, shared = 2')
def f_diffie_hellman(p, g, a, b):
    p, g = _big_int(p, 'p'), _big_int(g, 'g')
    a, b = _big_int(a, 'a'), _big_int(b, 'b')
    if p < 3 or not sp.isprime(p):
        raise CalcError('p must be a prime')
    A, B = pow(g, a, p), pow(g, b, p)
    s1, s2 = pow(B, a, p), pow(A, b, p)
    return Labeled([('A', A), ('B', B), ('shared', s1 if s1 == s2 else None)])


@register('pollard_rho', 'crypto',
          'pollard_rho(n)', "a nontrivial factor found with Pollard's rho",
          'pollard_rho(8051)', '97')
def f_pollard_rho(n):
    from sympy.ntheory import pollard_rho
    n = _big_int(n, bits=256)
    if n < 4 or sp.isprime(n):
        raise CalcError('n must be composite')
    r = pollard_rho(n)
    if r is None:
        raise CalcError('no factor found; try another method')
    return r


@register('fermat_factor', 'crypto', 'fermat_factor(n)',
          "Fermat's method: n = a^2 - b^2 = (a - b)(a + b), fast when the factors are close",
          'fermat_factor(5959)', '[59, 101]')
def f_fermat_factor(n):
    n = _big_int(n, bits=1024)
    if n < 3 or n % 2 == 0:
        raise CalcError('n must be odd and at least 3')
    a = math.isqrt(n)
    if a * a < n:
        a += 1
    for _ in range(1_000_000):
        b2 = a * a - n
        b = math.isqrt(b2)
        if b * b == b2:
            return [a - b, a + b]
        a += 1
    raise CalcError('no factorization found within 1000000 steps')


# --- algorithms, complexity, automata and computability ----------------------------------------

@register('ackermann', 'cs', 'ackermann(m, n)',
          'Ackermann function: computable but not primitive recursive (small arguments only)',
          'ackermann(2, 3)', '9')
def f_ackermann(m, n):
    m, n = _int(m, 'm', 0), _int(n, 'n', 0)
    if m == 0:
        return n + 1
    if m == 1:
        return n + 2
    if m == 2:
        return 2 * n + 3
    if m == 3:
        if n > 10_000:
            raise CalcError('result too large')
        return 2 ** (n + 3) - 3
    if m == 4 and n <= 2:
        return 2 ** (2 ** (2 ** (n + 2) if n else 4) if n else 16) - 3 if n else 13
    raise CalcError('the result is astronomically large for these arguments')


@register('compare_growth', 'cs', 'compare_growth(f, g, n)',
          'asymptotic comparison of f and g as n -> oo (o, Theta or omega)',
          'compare_growth(n log(n), n^2, n)', 'f = o(g): g grows faster')
def f_compare_growth(f, g, n):
    f, g, n = _expr(f, 'f'), _expr(g, 'g'), _symbol(n)
    L = sp.limit(f / g, n, sp.oo)
    if L == 0:
        return Text('f = o(g): g grows faster')
    if L in (sp.oo, -sp.oo):
        return Text('f = omega(g): f grows faster')
    if L.is_number and L.is_finite:
        return Text(f'f = Theta(g): same growth (f/g -> {sstr(L)})')
    raise CalcError('the limit of f/g does not exist')


@register('master_theorem', 'cs', 'master_theorem(a, b, d)',
          'solution of T(n) = a*T(n/b) + O(n^d)', 'master_theorem(2, 2, 1)', 'Theta(n^1*log(n))')
def f_master_theorem(a, b, d):
    a, b, d = _positive(a, 'a'), _real(b, 'b'), _nonneg(d, 'd')
    if (b <= 1) == sp.true:
        raise CalcError('b must be greater than 1')
    crit = sp.nsimplify(sp.log(a) / sp.log(b))
    if sp.simplify(crit - d) == 0:
        return Text(f'Theta(n^{sstr(d)}*log(n))')
    if (crit < d) == sp.true:
        return Text(f'Theta(n^{sstr(d)})')
    exp = crit if crit.is_Rational else sp.log(a, b)
    return Text(f'Theta(n^({sstr(exp)})) ≈ Theta(n^{sstr(sp.N(crit, 6))})')


@register('dfa', 'cs', 'dfa(transitions, start, accepting, word)',
          'run a deterministic finite automaton; transitions as [state, symbol, next]',
          'dfa([[0, 0, 0], [0, 1, 1], [1, 0, 1], [1, 1, 0]], 0, [1], [1, 0, 1, 1])', 'true')
def f_dfa(transitions, start, accepting, word):
    table = {}
    for t in _seq(transitions, 'transitions', 10_000):
        t = _unwrap(t)
        if not isinstance(t, (list, tuple)) or len(t) != 3:
            raise CalcError('each transition must be [state, symbol, next]')
        key = (t[0], t[1])
        if key in table and table[key] != t[2]:
            raise CalcError('the automaton is not deterministic')
        table[key] = t[2]
    state = _unwrap(start)
    accept = set(_seq(accepting, 'accepting states'))
    for symbol in _seq(word, 'word'):
        key = (state, symbol)
        if key not in table:
            return False
        state = table[key]
    return state in accept


# --- 8. Linear algebra and tensors -------------------------------------------------------------

@register('matrix', 'linalg', 'matrix(rows)', 'matrix from rows (lists of lists are matrices '
          'in calculations too)', 'matrix([[1, 2], [3, 4]]) * [1, 1]', '[3, 7]')
def f_matrix(rows):
    return _matrix(rows)


@register('det', 'linalg', 'det(A)', 'determinant', 'det([[1, 2], [3, 4]])', '-2')
def f_det(A):
    return _square(A).det()


@register('inv', 'linalg', 'inv(A)', 'inverse matrix', 'inv([[1, 2], [3, 4]])',
          '[[-2, 1], [3/2, -1/2]]')
def f_inv(A):
    A = _square(A)
    if A.det() == 0:
        raise CalcError('the matrix is singular (determinant 0)')
    return A.inv()


@register('transpose', 'linalg', 'transpose(A)', 'transpose', 'transpose([[1, 2], [3, 4]])',
          '[[1, 3], [2, 4]]')
def f_transpose(A):
    return _matrix(A).T


@register('rank', 'linalg', 'rank(A)', 'rank', 'rank([[1, 2], [2, 4]])', '1')
def f_rank(A):
    return _matrix(A).rank()


@register('rref', 'linalg', 'rref(A)', 'reduced row echelon form',
          'rref([[1, 2, 3], [4, 5, 6]])', '[[1, 0, -1], [0, 1, 2]]')
def f_rref(A):
    return _matrix(A).rref()[0]


@register('trace', 'linalg', 'trace(A)', 'sum of the diagonal', 'trace([[1, 2], [3, 4]])', '5')
def f_trace(A):
    return _square(A).trace()


@register('eigenvals', 'linalg', 'eigenvals(A)', 'eigenvalues {value: multiplicity}',
          'eigenvals([[2, 1], [1, 2]])', '{1: 1, 3: 1}')
def f_eigenvals(A):
    return dict(sorted(_square(A).eigenvals().items(), key=lambda kv: sp.default_sort_key(kv[0])))


@register('eigenvects', 'linalg', 'eigenvects(A)',
          'eigenvalues with multiplicity and eigenvectors',
          'eigenvects([[2, 1], [1, 2]])', '[(1, 1, [[-1, 1]]), (3, 1, [[1, 1]])]')
def f_eigenvects(A):
    return [(val, mult, [list(v) for v in vecs]) for val, mult, vecs in
            sorted(_square(A).eigenvects(), key=lambda t: sp.default_sort_key(t[0]))]


@register('charpoly', 'linalg', 'charpoly(A, x)', 'characteristic polynomial det(x*I - A)',
          'charpoly([[2, 1], [1, 2]], x)', 'x^2 - 4*x + 3')
def f_charpoly(A, x=None):
    x = _symbol(x) if x is not None else sp.Symbol('x')
    return _square(A).charpoly(x).as_expr()


@register('nullspace', 'linalg', 'nullspace(A)', 'basis of the null space (kernel)',
          'nullspace([[1, 2], [2, 4]])', '[[-2, 1]]')
def f_nullspace(A):
    return [list(v) for v in _matrix(A).nullspace()]


@register('columnspace', 'linalg', 'columnspace(A)', 'basis of the column space (image)',
          'columnspace([[1, 2], [2, 4]])', '[[1, 2]]')
def f_columnspace(A):
    return [list(v) for v in _matrix(A).columnspace()]


@register('diagonalize', 'linalg', 'diagonalize(A)', 'P and D with A = P*D*P^-1',
          'diagonalize([[2, 1], [1, 2]])', 'P = [[-1, 1], [1, 1]], D = [[1, 0], [0, 3]]')
def f_diagonalize(A):
    A = _square(A)
    if not A.is_diagonalizable():
        raise CalcError('the matrix is not diagonalizable')
    P, D = A.diagonalize()
    return Labeled([('P', sp.ImmutableMatrix(P)), ('D', sp.ImmutableMatrix(D))])


@register('lu', 'linalg', 'lu(A)', 'LU decomposition (row swaps listed as perm)',
          'lu([[2, 1], [4, 5]])', 'L = [[1, 0], [2, 1]], U = [[2, 1], [0, 3]], perm = []')
def f_lu(A):
    L, U, perm = sp.Matrix(_square(A)).LUdecomposition()
    return Labeled([('L', sp.ImmutableMatrix(L)), ('U', sp.ImmutableMatrix(U)), ('perm', perm)])


@register('qr', 'linalg', 'qr(A)', 'QR decomposition (Q orthonormal columns)',
          'qr([[3, 0], [4, 5]])', 'Q = [[3/5, -4/5], [4/5, 3/5]], R = [[5, 4], [0, 3]]')
def f_qr(A):
    Q, R = sp.Matrix(_matrix(A)).QRdecomposition()
    return Labeled([('Q', sp.ImmutableMatrix(Q)), ('R', sp.ImmutableMatrix(R))])


@register('singular_values', 'linalg', 'singular_values(A)', 'singular values',
          'singular_values([[3, 0], [0, 4]])', '[4, 3]')
def f_singular_values(A):
    return sorted(sp.Matrix(_matrix(A)).singular_values(), key=lambda v: -v.evalf(30))


@register('dot', 'linalg', 'dot(u, v)', 'dot product', 'dot([1, 2, 3], [4, 5, 6])', '32')
def f_dot(u, v):
    u, v = _vector(u, 'u'), _vector(v, 'v')
    if u.shape != v.shape:
        raise CalcError('vectors must have the same length')
    return u.dot(v)


@register('cross', 'linalg', 'cross(u, v)', 'cross product of 3D vectors',
          'cross([1, 0, 0], [0, 1, 0])', '[0, 0, 1]')
def f_cross(u, v):
    u, v = _vector(u, 'u'), _vector(v, 'v')
    if len(u) != 3 or len(v) != 3:
        raise CalcError('cross product needs 3D vectors')
    return u.cross(v)


@register('norm', 'linalg', 'norm(v)', 'length of a vector (Frobenius norm of a matrix)',
          'norm([3, 4])', '5')
def f_norm(v):
    return _matrix(v).norm()


@register('unit', 'linalg', 'unit(v)', 'unit vector in the direction of v', 'unit([3, 4])',
          '[3/5, 4/5] = [0.6, 0.8]')
def f_unit(v):
    v = _vector(v)
    n = v.norm()
    if n.is_zero:
        raise CalcError('the zero vector has no direction')
    return v / n


@register('proj', 'linalg', 'proj(u, v)', 'projection of u onto v', 'proj([2, 3], [1, 0])',
          '[2, 0]')
def f_proj(u, v):
    u, v = _vector(u, 'u'), _vector(v, 'v')
    if v.dot(v) == 0:
        raise CalcError('cannot project onto the zero vector')
    return v * (u.dot(v) / v.dot(v))


@register('eye', 'linalg', 'eye(n)', 'n x n identity matrix', 'eye(2)', '[[1, 0], [0, 1]]',
          aliases=('identity',))
def f_eye(n):
    return sp.ImmutableMatrix(sp.eye(_int(n, 'n', 1, MAX_MATRIX_DIM)))


@register('ones', 'linalg', 'ones(m, n=m)', 'matrix of ones', 'ones(2, 3)',
          '[[1, 1, 1], [1, 1, 1]]')
def f_ones(m, n=None):
    m = _int(m, 'rows', 1, MAX_MATRIX_DIM)
    n = m if n is None else _int(n, 'columns', 1, MAX_MATRIX_DIM)
    return sp.ImmutableMatrix(sp.ones(m, n))


@register('diag', 'linalg', 'diag(a, b, ...)', 'diagonal matrix', 'diag(1, 2, 3)',
          '[[1, 0, 0], [0, 2, 0], [0, 0, 3]]')
def f_diag(*args):
    items = [_expr(a) for a in _args_or_list(args)]
    if not items or len(items) > MAX_MATRIX_DIM:
        raise CalcError(f'diag needs 1 to {MAX_MATRIX_DIM} values')
    return sp.ImmutableMatrix(sp.diag(*items))


@register('solve_linear', 'linalg', 'solve_linear(A, b)', 'solve A*x = b (free parameters as tau)',
          'solve_linear([[2, 1], [1, 3]], [3, 5])', '[4/5, 7/5] = [0.8, 1.4]')
def f_solve_linear(A, b):
    A, b = _matrix(A, 'A'), _vector(b, 'b')
    if A.rows != len(b):
        raise CalcError('A and b do not match')
    try:
        sol, params = sp.Matrix(A).gauss_jordan_solve(sp.Matrix(b))
    except ValueError:
        raise CalcError('the system has no solution') from None
    if params.shape[0]:
        taus = list(params)
        names = sp.symbols(f't0:{len(taus)}')
        sol = sol.xreplace(dict(zip(taus, names)))
    return sp.ImmutableMatrix(sol)


@register('gram_schmidt', 'linalg', 'gram_schmidt([v1, v2, ...], normalize=false)',
          'orthogonal (or orthonormal) basis', 'gram_schmidt([[1, 1], [1, 0]])',
          '[[1, 1], [1/2, -1/2]]')
def f_gram_schmidt(vectors, normalize=False):
    vs = [sp.Matrix(_vector(v, 'vector')) for v in _seq(vectors, 'vectors', MAX_MATRIX_DIM)]
    return [list(v) for v in sp.GramSchmidt(vs, _bool(normalize))]


@register('expm', 'linalg', 'expm(A)', 'matrix exponential e^A', 'expm([[0, 1], [0, 0]])',
          '[[1, 1], [0, 1]]')
def f_expm(A):
    return sp.ImmutableMatrix(sp.Matrix(_square(A)).exp())


@register('kron', 'linalg', 'kron(A, B)', 'Kronecker (tensor) product',
          'kron([[1, 2]], [[1], [1]])',
          '[[1, 2], [1, 2]]')
def f_kron(A, B):
    A, B = _matrix(A, 'A'), _matrix(B, 'B')
    if A.rows * B.rows > MAX_MATRIX_DIM or A.cols * B.cols > MAX_MATRIX_DIM:
        raise CalcError('result is too large')
    return sp.ImmutableMatrix(sp.kronecker_product(sp.Matrix(A), sp.Matrix(B)))


@register('outer', 'linalg', 'outer(u, v)', 'outer product u*v^T', 'outer([1, 2], [3, 4])',
          '[[3, 4], [6, 8]]')
def f_outer(u, v):
    return _vector(u, 'u') * _vector(v, 'v').T


@register('hadamard', 'linalg', 'hadamard(A, B)', 'elementwise product',
          'hadamard([[1, 2], [3, 4]], [[2, 2], [2, 2]])', '[[2, 4], [6, 8]]')
def f_hadamard(A, B):
    A, B = _matrix(A, 'A'), _matrix(B, 'B')
    if A.shape != B.shape:
        raise CalcError('A and B must have the same shape')
    return A.multiply_elementwise(B)


def _shape_of(v, depth=0):
    if depth > 20:
        raise CalcError('nested too deeply')
    if isinstance(v, sp.MatrixBase):
        return [v.rows, v.cols]
    if isinstance(v, (list, tuple)):
        if not v:
            return [0]
        inner = [_shape_of(_unwrap(x), depth + 1) for x in v]
        if any(s != inner[0] for s in inner):
            raise CalcError('ragged nested list')
        return [len(v)] + inner[0]
    return []


@register('shape', 'linalg', 'shape(T)', 'dimensions of a nested list, matrix or tensor',
          'shape([[[1, 2], [3, 4]], [[5, 6], [7, 8]]])', '[2, 2, 2]')
def f_shape(T):
    return _shape_of(_unwrap(T))


def _flatten(v, out, depth=0):
    v = _unwrap(v)
    if depth > 20:
        raise CalcError('nested too deeply')
    if isinstance(v, (list, tuple)):
        for x in v:
            _flatten(x, out, depth + 1)
    elif isinstance(v, sp.MatrixBase):
        out.extend(list(v))
    else:
        out.append(v)
    if len(out) > MAX_ITEMS:
        raise CalcError(f'more than {MAX_ITEMS} elements')


@register('flatten', 'linalg', 'flatten(T)', 'all elements of a nested list in order',
          'flatten([[1, 2], [3, [4, 5]]])', '[1, 2, 3, 4, 5]')
def f_flatten(T):
    out = []
    _flatten(T, out)
    return out


@register('reshape', 'linalg', 'reshape(T, [d1, d2, ...])', 'arrange the elements in a new shape',
          'reshape([1, 2, 3, 4, 5, 6], [2, 3])', '[[1, 2, 3], [4, 5, 6]]')
def f_reshape(T, dims):
    items = f_flatten(T)
    dims = [_int(d, 'dimension', 1, MAX_ITEMS) for d in _seq(dims, 'shape')]
    if math.prod(dims) != len(items):
        raise CalcError(f'cannot reshape {len(items)} elements into {dims}')

    def build(flat, shape):
        if len(shape) == 1:
            return list(flat)
        step = len(flat) // shape[0]
        return [build(flat[i * step:(i + 1) * step], shape[1:]) for i in range(shape[0])]

    return build(items, dims)


# --- mathematics for machine learning -----------------------------------------------------

@register('sigmoid', 'ml', 'sigmoid(x)', 'logistic function 1/(1 + e^-x)', 'sigmoid(0)',
          '1/2 = 0.5')
def f_sigmoid(x):
    return 1 / (1 + sp.exp(-_expr(x, 'x')))


@register('relu', 'ml', 'relu(x)', 'max(0, x)', 'relu(-3)', '0')
def f_relu(x):
    return sp.Max(0, _expr(x, 'x'))


@register('logit', 'ml', 'logit(p)', 'log-odds log(p/(1 - p))', 'logit(1/2)', '0')
def f_logit(p):
    p = _prob(p)
    if p in (0, 1):
        raise CalcError('p must be strictly between 0 and 1')
    return sp.log(p / (1 - p))


@register('softmax', 'ml', 'softmax(list)', 'e^x_i / sum e^x_j', 'softmax([0, 0])',
          '[1/2, 1/2] = [0.5, 0.5]')
def f_softmax(values):
    xs = _numbers(values, 'values')
    exps = [sp.exp(x) for x in xs]
    total = sp.Add(*exps)
    return [sp.simplify(e / total) for e in exps]


@register('mse', 'ml', 'mse(y, yhat)', 'mean squared error', 'mse([1, 2, 3], [1, 2, 5])',
          '4/3 ≈ 1.33333333333333')
def f_mse(y, yhat):
    a, b = _paired(y, yhat, 1)
    return sp.Add(*[(u - v) ** 2 for u, v in zip(a, b)]) / len(a)


@register('mae', 'ml', 'mae(y, yhat)', 'mean absolute error', 'mae([1, 2, 3], [2, 2, 5])', '1')
def f_mae(y, yhat):
    a, b = _paired(y, yhat, 1)
    return sp.Add(*[sp.Abs(u - v) for u, v in zip(a, b)]) / len(a)


@register('log_loss', 'ml', 'log_loss(y, p)', 'binary cross-entropy (natural log), labels 0/1',
          'log_loss([1, 0], [0.9, 0.1])', '0.105360515657826')
def f_log_loss(y, p):
    labels = [_int(v, 'label', 0, 1) for v in _seq(y, 'labels')]
    probs = [_prob(v) for v in _seq(p, 'probabilities')]
    if len(labels) != len(probs):
        raise CalcError('labels and probabilities must have the same length')
    terms = []
    for t, q in zip(labels, probs):
        q = q if t == 1 else 1 - q
        if q.is_zero:
            return sp.oo
        terms.append(-sp.log(q))
    return sp.simplify(sp.Add(*terms) / len(terms))


@register('hoeffding', 'ml', 'hoeffding(n, eps)',
          'Hoeffding bound 2*exp(-2*n*eps^2) on P(|sample mean - mean| >= eps), '
          'values in [0, 1]',
          'hoeffding(1000, 0.05)', '2*exp(-5) ≈ 0.0134758939981709')
def f_hoeffding(n, eps):
    return 2 * sp.exp(-2 * _positive(n, 'n') * _positive(eps, 'eps') ** 2)


@register('pac_samples', 'ml', 'pac_samples(eps, delta, H)',
          'PAC sample size ceil((ln|H| + ln(1/delta))/eps) for a finite, realizable '
          'hypothesis class',
          'pac_samples(0.1, 0.05, 1000)', '100')
def f_pac_samples(eps, delta, H):
    eps, delta, H = _positive(eps, 'eps'), _prob(delta, 'delta'), _positive(H, '|H|')
    if delta.is_zero:
        raise CalcError('delta must be positive')
    return sp.ceiling((sp.log(H) + sp.log(1 / delta)) / eps)


@register('vc_bound', 'ml', 'vc_bound(n, d, delta)',
          'VC generalization gap bound sqrt((d*(ln(2n/d) + 1) + ln(4/delta))/n)',
          'vc_bound(10000, 10, 0.05)', None)
def f_vc_bound(n, d, delta):
    n, d, delta = _positive(n, 'n'), _positive(d, 'd'), _prob(delta, 'delta')
    if delta.is_zero:
        raise CalcError('delta must be positive')
    return sp.sqrt((d * (sp.log(2 * n / d) + 1) + sp.log(4 / delta)) / n)


@register('sgd_linreg', 'ml', 'sgd_linreg(xs, ys, rate=0.01, epochs=200, seed=0)',
          'fit y = k*x + m with stochastic gradient descent (shuffled samples)',
          'sgd_linreg([0, 1, 2, 3], [1, 3, 5, 7], 0.05, 500)', None)
def f_sgd_linreg(xs, ys, rate=sp.Rational(1, 100) if sp else None, epochs=200, seed=0):
    x, y = _paired(xs, ys)
    xf, yf = [float(v) for v in x], [float(v) for v in y]
    lr = float(_positive(rate, 'rate'))
    epochs = _int(epochs, 'epochs', 1, 100_000)
    if epochs * len(xf) > 5_000_000:
        raise CalcError('too many updates (epochs * samples > 5000000)')
    rng = random.Random(_int(seed, 'seed'))
    k = m = 0.0
    idx = list(range(len(xf)))
    for _ in range(epochs):
        rng.shuffle(idx)
        for i in idx:
            err = k * xf[i] + m - yf[i]
            k -= lr * err * xf[i]
            m -= lr * err
            if not (math.isfinite(k) and math.isfinite(m)):
                raise CalcError('diverged; use a smaller rate')
    return Labeled([('k', sp.Float(k, 15)), ('m', sp.Float(m, 15))])

# ===========================================================================
# Tokenizer and rewriting into Python expression syntax
# ===========================================================================

_TOKEN_RE = re.compile(r'''
    (?P<ws>\s+)
  | (?P<number>
        0[xX](?:_?[0-9a-fA-F])+
      | 0[bB](?:_?[01])+
      | 0[oO](?:_?[0-7])+
      | (?:\d(?:_?\d)*(?:\.(?:\d(?:_?\d)*)?)?|\.\d(?:_?\d)*)(?:[eE][+-]?\d(?:_?\d)*)?[jJ]?
    )
  | (?P<prime>[^\W\d]\w*'+)
  | (?P<name>[^\W\d]\w*)
  | (?P<string>"[^"\\\n]*"|'[^'\\\n]*')
  | (?P<op>\*\*|//|:=|==|!=|<=|>=|<<|>>|[-+*/%^()\[\]{},<>=!&|~@:;°√∛∜])
''', re.VERBOSE)

_UNICODE = {
    '×': '*', '·': '*', '⋅': '*', '∗': '*', '÷': '/', '∕': '/', '−': '-', '–': '-',
    '²': '^2', '³': '^3', '≤': '<=', '≥': '>=', '≠': '!=', '∞': 'oo', 'π': 'pi',
    '∧': '&', '∨': '|', '¬': '~', '∪': '|', '∩': '&', '∈': ' in ',
}
_KEYWORD_OPS = frozenset({'and', 'or', 'not', 'in', 'if', 'else'})
_KEYWORD_VALUES = frozenset({'True', 'False', 'None'})
_BINARY_OPS = frozenset({'+', '-', '*', '/', '//', '**', '^', '<', '>', '<=', '>=', '==',
                         '!=', '&', '|', '@', '<<', '>>', '%'})
_CLOSERS = {')': '(', ']': '[', '}': '{'}


class Tok:
    __slots__ = ('kind', 'text', 'pos', 'end')

    def __init__(self, kind, text, pos=-1, end=-1):
        self.kind = kind
        self.text = text
        self.pos = pos
        self.end = end

    def is_op(self, *texts):
        return self.kind == 'op' and self.text in texts

    def __repr__(self):
        return f'Tok({self.kind}, {self.text!r})'


def _operand_like(tok):
    return tok.kind in ('number', 'string') or (
        tok.kind == 'name' and tok.text not in _KEYWORD_OPS)


def tokenize(text):
    for src, dst in _UNICODE.items():
        text = text.replace(src, dst)
    tokens = []
    pos = 0
    while pos < len(text):
        m = _TOKEN_RE.match(text, pos)
        if not m:
            raise CalcError(f'unexpected character {text[pos]!r} at position {pos + 1}')
        kind = m.lastgroup
        if kind != 'ws':
            value = m.group()
            if kind in ('name', 'prime'):
                base = value.rstrip("'")
                if base.startswith('_'):
                    raise CalcError(f'names starting with _ are not allowed: {base}')
                if keyword.iskeyword(base) and base not in _KEYWORD_OPS | _KEYWORD_VALUES:
                    raise CalcError(f'{base!r} is not allowed')
                if kind == 'prime' and base in _KEYWORD_OPS | _KEYWORD_VALUES:
                    raise CalcError(f'unexpected quote after {base!r}')
            if kind == 'string' and len(value) - 2 > MAX_STRING_CHARS:
                raise CalcError(f'string longer than {MAX_STRING_CHARS} characters')
            tokens.append(Tok(kind, value, pos, m.end()))
        pos = m.end()
    return text, tokens


def _check_brackets(tokens):
    stack = []
    for t in tokens:
        if t.is_op('(', '[', '{'):
            stack.append(t.text)
            if len(stack) > MAX_BRACKET_DEPTH:
                raise CalcError(f'brackets are nested too deeply (limit {MAX_BRACKET_DEPTH})')
        elif t.is_op(')', ']', '}'):
            if not stack or stack[-1] != _CLOSERS[t.text]:
                raise CalcError(f'unbalanced {t.text!r}')
            stack.pop()
    if stack:
        raise CalcError(f'missing closing bracket for {stack[-1]!r}')


def _split_top(tokens, sep):
    """Split tokens at top-level operator sep."""
    parts, current, depth = [], [], 0
    for t in tokens:
        if t.is_op('(', '[', '{'):
            depth += 1
        elif t.is_op(')', ']', '}'):
            depth -= 1
        if depth == 0 and t.is_op(sep):
            parts.append(current)
            current = []
        else:
            current.append(t)
    parts.append(current)
    return parts


def _matching_open(out, close_index):
    depth = 0
    for i in range(close_index, -1, -1):
        t = out[i]
        if t.is_op(')', ']', '}'):
            depth += 1
        elif t.is_op('(', '[', '{'):
            depth -= 1
            if depth == 0:
                return i
    raise CalcError('unbalanced brackets')


def _matching_close(toks, open_index):
    depth = 0
    for i in range(open_index, len(toks)):
        t = toks[i]
        if t.is_op('(', '[', '{'):
            depth += 1
        elif t.is_op(')', ']', '}'):
            depth -= 1
            if depth == 0:
                return i
    raise CalcError('unbalanced brackets')


def _operand_start(out, symbol):
    """Index in out where the operand before a postfix operator starts."""
    if not out:
        raise CalcError(f'{symbol!r} needs a value before it')
    i = len(out) - 1
    t = out[i]
    if t.is_op(')', ']', '}'):
        i = _matching_open(out, i)
        # f(x)!, M[0]!, f(x)[1]!
        while i > 0:
            prev = out[i - 1]
            if prev.kind == 'name' and prev.text not in _KEYWORD_OPS and out[i].is_op('(', '['):
                i -= 1
            elif prev.is_op(')', ']') and out[i].is_op('['):
                i = _matching_open(out, i - 1)
            else:
                break
        return i
    if _operand_like(t):
        return i
    raise CalcError(f'{symbol!r} needs a value before it')


def _is_postfix_percent(next_tok):
    return (next_tok is None or next_tok.is_op(')', ']', '}', ',', ';', '=', ':', '!', '°')
            or (next_tok.kind == 'op' and next_tok.text in _BINARY_OPS)
            or (next_tok.kind == 'name' and (next_tok.text in _KEYWORD_OPS
                                             or next_tok.text == 'of')))


def _rewrite_primes(tokens):
    """y'' + y = 0 -> diff(y(x), x, 2) + y(x) = 0 (prime notation for ODEs)."""
    primed = {t.text.rstrip("'") for t in tokens if t.kind == 'prime'}
    if not primed:
        return tokens
    names = {t.text for t in tokens if t.kind == 'name'}
    var = 't' if 't' in names and 'x' not in names else 'x'

    def applied(name):
        return [Tok('name', name), Tok('op', '('), Tok('name', var), Tok('op', ')')]

    out = []
    i = 0
    while i < len(tokens):
        t = tokens[i]
        nxt = tokens[i + 1] if i + 1 < len(tokens) else None
        if t.kind == 'prime':
            name = t.text.rstrip("'")
            order = len(t.text) - len(name)
            deriv = ([Tok('name', 'diff'), Tok('op', '(')] + applied(name)
                     + [Tok('op', ','), Tok('name', var), Tok('op', ','),
                        Tok('number', str(order)), Tok('op', ')')])
            if nxt is not None and nxt.is_op('('):
                close = _matching_close(tokens, i + 1)
                point = tokens[i + 1:close + 1]
                out += ([Tok('name', 'at'), Tok('op', '(')] + deriv + [Tok('op', ','),
                        Tok('name', var), Tok('op', ',')] + point + [Tok('op', ')')])
                i = close + 1
                continue
            out += deriv
        elif t.kind == 'name' and t.text in primed and not (nxt is not None and nxt.is_op('(')):
            out += applied(t.text)
        else:
            out.append(t)
        i += 1
    return out


def rewrite(tokens):
    """Rewrite calculator tokens into Python expression source."""
    if not tokens:
        raise CalcError('empty expression')
    # Postfix operators: n!, 15%, 30°
    out = []
    for i, t in enumerate(tokens):
        nxt = tokens[i + 1] if i + 1 < len(tokens) else None
        if t.is_op('!'):
            s = _operand_start(out, '!')
            out[s:] = [Tok('name', 'factorial'), Tok('op', '(')] + out[s:] + [Tok('op', ')')]
        elif t.is_op('%') and _is_postfix_percent(nxt):
            s = _operand_start(out, '%')
            out[s:] = [Tok('op', '(')] + out[s:] + [Tok('op', '/'), Tok('number', '100'),
                                                    Tok('op', ')')]
        elif t.kind == 'name' and t.text == 'of' and i > 0 and tokens[i - 1].is_op('%'):
            out.append(Tok('op', '*'))  # 20% of 150
        elif t.is_op('°'):
            s = _operand_start(out, '°')
            out[s:] = ([Tok('op', '(')] + out[s:]
                       + [Tok('op', '*'), Tok('name', 'pi'), Tok('op', '/'),
                          Tok('number', '180'), Tok('op', ')')])
        else:
            out.append(t)
    # Prefix square root: √2, √(x+1), √x
    i = len(out) - 1
    while i >= 0:
        if out[i].is_op('√', '∛', '∜'):
            symbol = out[i].text
            j = i + 1
            if j >= len(out):
                raise CalcError(f'{symbol} needs a value after it')
            t = out[j]
            if t.is_op('('):
                end = _matching_close(out, j)
            elif t.kind == 'name' and j + 1 < len(out) and out[j + 1].is_op('('):
                end = _matching_close(out, j + 1)
            elif _operand_like(t):
                end = j
            else:
                raise CalcError(f'{symbol} needs a value after it')
            func, extra = {'√': ('sqrt', []), '∛': ('cbrt', []),
                           '∜': ('root', [Tok('op', ','), Tok('number', '4')])}[symbol]
            out[i:end + 1] = ([Tok('name', func), Tok('op', '(')] + out[j:end + 1]
                              + extra + [Tok('op', ')')])
        i -= 1
    # Implicit multiplication: 2x, 2(x+1), (a)(b), x y, 2pi r
    result = []
    for t in out:
        if result:
            a = result[-1]
            a_end = (a.kind == 'number' or (a.kind == 'name' and a.text not in _KEYWORD_OPS)
                     or a.is_op(')', ']'))
            b_start = (t.kind == 'number' or (t.kind == 'name' and t.text not in _KEYWORD_OPS)
                       or t.is_op('(', '['))
            if a_end and b_start:
                call = a.kind == 'name' and t.is_op('(')
                index = (a.kind == 'name' or a.is_op(')', ']')) and t.is_op('[')
                numbers = a.kind == 'number' and t.kind == 'number'
                if not (call or index or numbers):
                    result.append(Tok('op', '*'))
        result.append(Tok('op', '**') if t.is_op('^') else t)
    for t in result:
        if t.is_op('°', '√', '∛', '∜', '!', ':=', ';'):
            raise CalcError(f'unexpected {t.text!r}')
        if t.kind == 'prime':
            raise CalcError(f'unexpected quote in {t.text!r}')
    return ' '.join(t.text for t in result)


# ===========================================================================
# Evaluator
# ===========================================================================

_ALLOWED_NODES = (
    ast.Expression, ast.BinOp, ast.UnaryOp, ast.BoolOp, ast.Compare, ast.Call, ast.Name,
    ast.Constant, ast.List, ast.Tuple, ast.Set, ast.Dict, ast.Subscript, ast.Slice,
    ast.IfExp, ast.Load,
    ast.Add, ast.Sub, ast.Mult, ast.MatMult, ast.Div, ast.FloorDiv, ast.Mod, ast.Pow,
    ast.LShift, ast.RShift, ast.BitAnd, ast.BitOr, ast.BitXor,
    ast.UAdd, ast.USub, ast.Not, ast.Invert, ast.And, ast.Or,
    ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.In, ast.NotIn,
)

_NUMBER_RE = re.compile(r'(?P<mant>[0-9_.]+)(?:[eE](?P<exp>[+-]?[0-9_]+))?$')


def _constants():
    S = sp.S
    return {
        'pi': sp.pi, 'e': sp.E, 'E': sp.E, 'I': sp.I, 'i': sp.I, 'oo': sp.oo, 'inf': sp.oo,
        'infinity': sp.oo, 'golden': sp.GoldenRatio, 'GoldenRatio': sp.GoldenRatio,
        'euler_gamma': sp.EulerGamma, 'catalan_const': sp.Catalan,
        'true': sp.true, 'false': sp.false, 'zoo': sp.zoo, 'nan': sp.nan,
        'Reals': S.Reals, 'Integers': S.Integers, 'Naturals': S.Naturals,
        'Naturals0': S.Naturals0, 'Rationals': S.Rationals, 'Complexes': S.Complexes,
        'EmptySet': S.EmptySet,
    }


CONSTANTS = {}


class Session:
    """Variables and settings that live across statements (and REPL lines)."""

    def __init__(self, precision=DEFAULT_PRECISION, numeric=False, timeout=DEFAULT_TIMEOUT):
        self.precision = precision
        self.numeric = numeric
        self.timeout = timeout
        self.vars = {}
        self.funcs = {}


def _exact_decimal(text):
    text = text.replace('_', '')
    imag = text[-1] in 'jJ'
    if imag:
        text = text[:-1]
    m = _NUMBER_RE.match(text)
    if not m:
        raise CalcError(f'invalid number {text}')
    exp = int(m.group('exp') or 0)
    value = sp.Float(text, max(DEFAULT_PRECISION, STATE.precision)) if abs(exp) > 1000 \
        else sp.Rational(text)
    return value * sp.I if imag else value


def _is_container(v):
    return isinstance(v, (list, tuple, sp.MatrixBase))


class Evaluator:
    def __init__(self, session, source, undefined_functions=frozenset(), local=None):
        self.session = session
        self.source = source
        self.undef = undefined_functions
        self.local = local or {}

    def eval(self, node):
        if not isinstance(node, _ALLOWED_NODES):
            raise CalcError(f'unsupported syntax: {type(node).__name__}')
        method = getattr(self, '_' + type(node).__name__)
        return method(node)

    # --- leaves -----------------------------------------------------------

    def _Expression(self, node):
        return self.eval(node.body)

    def _Constant(self, node):
        v = node.value
        if isinstance(v, bool):
            return sp.true if v else sp.false
        if v is None:
            return None
        if isinstance(v, int):
            return sp.Integer(v)
        if isinstance(v, (float, complex)):
            return _exact_decimal(ast.get_source_segment(self.source, node))
        if isinstance(v, str):
            return v
        raise CalcError('unsupported constant')

    def _Name(self, node):
        name = node.id
        if name in self.local:
            return self.local[name]
        if name in self.session.vars:
            return self.session.vars[name]
        if name in CONSTANTS:
            return CONSTANTS[name]
        if name in FUNCTIONS or name in self.session.funcs:
            raise CalcError(f'{name} is a function: write {name}(...)')
        return sp.Symbol(name)

    # --- containers -------------------------------------------------------

    def _items(self, nodes):
        if len(nodes) > MAX_ITEMS:
            raise CalcError(f'more than {MAX_ITEMS} elements')
        return [_unwrap(self.eval(n)) for n in nodes]

    def _List(self, node):
        return self._items(node.elts)

    def _Tuple(self, node):
        return tuple(self._items(node.elts))

    def _Set(self, node):
        items = self._items(node.elts)
        for x in items:
            if isinstance(x, (list, dict, str)) or x is None:
                raise CalcError('set elements must be numbers, expressions or tuples')
        return sp.FiniteSet(*items)

    def _Dict(self, node):
        if not node.keys:
            return sp.S.EmptySet
        if any(k is None for k in node.keys):
            raise CalcError('unsupported syntax: **')
        keys = self._items(node.keys)
        values = self._items(node.values)
        return dict(zip(keys, values))

    def _Subscript(self, node):
        value = _unwrap(self.eval(node.value))
        index = self._index(node.slice)
        if not isinstance(value, (list, tuple, sp.MatrixBase, str)):
            raise CalcError('only lists, tuples and matrices can be indexed')
        try:
            result = value[index]
        except (IndexError, TypeError, ValueError) as exc:
            raise CalcError(f'index error: {exc}') from None
        return normalize(result)

    def _index(self, node):
        if isinstance(node, ast.Slice):
            parts = [None if n is None else _int(self.eval(n), 'index')
                     for n in (node.lower, node.upper, node.step)]
            return slice(*parts)
        if isinstance(node, ast.Tuple):
            return tuple(self._index(n) for n in node.elts)
        if sys.version_info < (3, 9) and isinstance(node, ast.Index):  # pragma: no cover
            return self._index(node.value)
        return _int(self.eval(node), 'index')

    # --- operators --------------------------------------------------------

    def _BinOp(self, node):
        return binop(node.op, self.eval(node.left), self.eval(node.right))

    def _UnaryOp(self, node):
        v = _unwrap(self.eval(node.operand))
        if isinstance(v, str) or v is None:
            raise CalcError('a string cannot be used in a calculation')
        op = node.op
        if isinstance(op, ast.UAdd):
            return v
        if isinstance(op, ast.USub):
            if isinstance(v, (list, tuple)):
                return -_matrix(v)
            return -v
        if isinstance(op, ast.Not):
            return _logic_not(v)
        if isinstance(op, ast.Invert):
            if isinstance(v, sp.Basic) and v.is_Integer:
                return sp.Integer(~int(v))
            return _logic_not(v)
        raise CalcError('unsupported operator')

    def _BoolOp(self, node):
        values = [_unwrap(self.eval(v)) for v in node.values]
        func = sp.And if isinstance(node.op, ast.And) else sp.Or
        try:
            return func(*values)
        except (TypeError, ValueError) as exc:
            raise CalcError(f'and/or need true/false values or conditions: {exc}') from None

    def _Compare(self, node):
        left = _unwrap(self.eval(node.left))
        results = []
        for op, comparator in zip(node.ops, node.comparators):
            right = _unwrap(self.eval(comparator))
            results.append(compare(op, left, right))
            left = right
        if len(results) == 1:
            return results[0]
        return sp.And(*results)

    def _IfExp(self, node):
        cond = _unwrap(self.eval(node.test))
        if cond in (True, sp.true):
            return self.eval(node.body)
        if cond in (False, sp.false):
            return self.eval(node.orelse)
        body, orelse = _unwrap(self.eval(node.body)), _unwrap(self.eval(node.orelse))
        try:
            return sp.Piecewise((body, cond), (orelse, True))
        except (TypeError, ValueError) as exc:
            raise CalcError(f'invalid condition: {exc}') from None

    # --- calls ------------------------------------------------------------

    def _Call(self, node):
        if node.keywords:
            raise CalcError('keyword arguments are not supported; pass values in order')
        if not isinstance(node.func, ast.Name):
            raise CalcError('only named functions can be called, such as sin(x)')
        name = node.func.id
        if any(isinstance(a, ast.Starred) for a in node.args):
            raise CalcError('unsupported syntax: *')
        args = [self.eval(a) for a in node.args]
        if name in self.local or name in self.session.vars:
            value = self.local[name] if name in self.local else self.session.vars[name]
            return self._implicit_product(name, value, args)
        if name in self.session.funcs:
            params, body = self.session.funcs[name]
            if len(args) != len(params):
                raise CalcError(f'{name} takes {len(params)} argument'
                                f'{"s" if len(params) != 1 else ""}')
            mapping = {p: _unwrap(a) for p, a in zip(params, args)}
            return normalize(_xreplace(body, mapping))
        info = FUNCTIONS.get(name)
        if info is not None:
            return call_function(info, args)
        if name in CONSTANTS:
            return self._implicit_product(name, CONSTANTS[name], args)
        if len(name) == 1:
            if name in self.undef:
                for a in args:
                    if not isinstance(_unwrap(a), sp.Expr):
                        raise CalcError(f'invalid argument for {name}(...)')
                return sp.Function(name)(*[_unwrap(a) for a in args])
            return self._implicit_product(name, sp.Symbol(name), args)
        suggestions = difflib.get_close_matches(name, list(FUNCTIONS), n=3)
        hint = f'; did you mean {", ".join(suggestions)}?' if suggestions else \
            '; see calc --list'
        raise CalcError(f'unknown function {name}{hint}')

    def _implicit_product(self, name, value, args):
        if len(args) != 1:
            raise CalcError(f'{name} is not a function')
        return binop(ast.Mult(), value, args[0])


def _xreplace(value, mapping):
    if isinstance(value, sp.Basic):
        return value.xreplace(mapping)
    if isinstance(value, (list, tuple)):
        return type(value)(_xreplace(v, mapping) for v in value)
    if isinstance(value, dict):
        return {_xreplace(k, mapping): _xreplace(v, mapping) for k, v in value.items()}
    return value


def _contains_strings(v, depth=0):
    if isinstance(v, str):
        return True
    if depth > 20:
        return False
    if isinstance(v, (list, tuple)):
        return any(_contains_strings(x, depth + 1) for x in v)
    if isinstance(v, dict):
        return any(_contains_strings(x, depth + 1) for x in list(v) + list(v.values()))
    return False


def call_function(info, args):
    if not info.strings and any(_contains_strings(a) for a in args):
        raise CalcError(f'{info.name} does not accept strings')
    if getattr(info.func, '__wrapped_sympy__', False):
        args = [_unwrap(a) for a in args]
        for a in args:
            if a is None or isinstance(a, dict):
                raise CalcError(f'invalid argument for {info.name}')
    else:
        try:
            inspect.signature(info.func).bind(*args)
        except TypeError:
            raise CalcError(f'usage: {info.signature}') from None
    try:
        result = info.func(*args)
    except (CalcError, KeyboardInterrupt):
        raise
    except RecursionError:
        raise CalcError(f'{info.name}: expression is nested too deeply') from None
    except MemoryError:
        raise CalcError(f'{info.name}: out of memory') from None
    except ZeroDivisionError:
        raise CalcError(f'{info.name}: division by zero') from None
    except Exception as exc:  # SymPy raises many exception types for invalid input
        message = str(exc).strip().splitlines()[0] if str(exc).strip() else type(exc).__name__
        raise CalcError(f'{info.name}: {message}') from None
    return normalize(result)


def _logic_not(v):
    if v in (True, sp.true):
        return sp.false
    if v in (False, sp.false):
        return sp.true
    try:
        return sp.Not(v)
    except (TypeError, ValueError, AttributeError):
        raise CalcError(f'not needs true/false or a condition, not {sstr(v)}') from None


def _is_int(v):
    return isinstance(v, sp.Basic) and v.is_Integer


def binop(op, a, b):
    a, b = _unwrap(a), _unwrap(b)
    for v in (a, b):
        if isinstance(v, str):
            raise CalcError('a string cannot be used in a calculation')
        if v is None or isinstance(v, dict):
            raise CalcError('invalid operand')
    if _is_container(a) or _is_container(b):
        return _matrix_binop(op, a, b)
    try:
        if isinstance(op, ast.Add):
            return a + b
        if isinstance(op, ast.Sub):
            return a - b
        if isinstance(op, (ast.Mult, ast.MatMult)):
            return a * b
        if isinstance(op, ast.Div):
            _check_divisor(b)
            return a / b
        if isinstance(op, ast.FloorDiv):
            _check_divisor(b)
            return sp.floor(a / b)
        if isinstance(op, ast.Mod):
            _check_divisor(b)
            return sp.Mod(a, b)
        if isinstance(op, ast.Pow):
            _check_pow_size(a, b)
            return a ** b
        if isinstance(op, (ast.BitAnd, ast.BitOr, ast.BitXor)):
            if _is_int(a) and _is_int(b):
                x, y = int(a), int(b)
                r = x & y if isinstance(op, ast.BitAnd) else x | y if isinstance(op, ast.BitOr) \
                    else x ^ y
                return sp.Integer(r)
            if isinstance(a, sp.Set) and isinstance(b, sp.Set):
                return sp.Intersection(a, b) if isinstance(op, ast.BitAnd) else sp.Union(a, b)
            func = {ast.BitAnd: sp.And, ast.BitOr: sp.Or, ast.BitXor: sp.Xor}[type(op)]
            return func(a, b)
        if isinstance(op, (ast.LShift, ast.RShift)):
            if not (_is_int(a) and _is_int(b)):
                raise CalcError('<< and >> need integers')
            shift = int(b)
            if shift < 0:
                raise CalcError('negative shift count')
            if isinstance(op, ast.LShift):
                if shift + abs(int(a)).bit_length() > MAX_POW_BITS:
                    raise CalcError('shifted result is too large')
                return sp.Integer(int(a) << shift)
            return sp.Integer(int(a) >> shift)
    except CalcError:
        raise
    except (TypeError, ValueError, AttributeError, NotImplementedError) as exc:
        raise CalcError(f'cannot calculate {_op_text(op)} with {sstr(a)} and {sstr(b)}'
                        f'{": " + str(exc) if str(exc) else ""}') from None
    raise CalcError('unsupported operator')


def _op_text(op):
    return {ast.Add: '+', ast.Sub: '-', ast.Mult: '*', ast.MatMult: '@', ast.Div: '/',
            ast.FloorDiv: '//', ast.Mod: '%', ast.Pow: '^', ast.BitAnd: '&', ast.BitOr: '|',
            ast.BitXor: 'xor', ast.LShift: '<<', ast.RShift: '>>'}.get(type(op), '?')


def _check_divisor(b):
    if isinstance(b, sp.Basic) and b.is_zero:
        raise CalcError('division by zero')


def _matrix_binop(op, a, b):
    am = _matrix(a) if isinstance(a, (list, tuple)) else a
    bm = _matrix(b) if isinstance(b, (list, tuple)) else b
    try:
        if isinstance(op, ast.Add):
            return am + bm
        if isinstance(op, ast.Sub):
            return am - bm
        if isinstance(op, (ast.Mult, ast.MatMult)):
            return am * bm
        if isinstance(op, ast.Div):
            if isinstance(bm, sp.MatrixBase):
                raise CalcError('cannot divide by a matrix; use inv()')
            _check_divisor(bm)
            return am / bm
        if isinstance(op, ast.Pow):
            if not isinstance(am, sp.MatrixBase) or isinstance(bm, sp.MatrixBase):
                raise CalcError('only a square matrix can be raised to a power')
            n = _int(bm, 'matrix power', -10_000, 10_000)
            return am ** n
    except CalcError:
        raise
    except (sp.ShapeError, sp.NonSquareMatrixError, TypeError, ValueError) as exc:
        raise CalcError(f'matrix {_op_text(op)}: {exc}') from None
    raise CalcError(f'{_op_text(op)} is not defined for lists and matrices')


def compare(op, a, b):
    for v in (a, b):
        if isinstance(v, str):
            raise CalcError('a string cannot be compared')
    try:
        if isinstance(op, (ast.In, ast.NotIn)):
            if isinstance(b, sp.Set):
                r = sp.Contains(a, b)
            elif isinstance(b, (list, tuple)):
                r = sp.true if a in b else sp.false
            elif getattr(b, 'is_group', False):
                r = sp.true if b.contains(a) else sp.false
            else:
                raise CalcError('"in" needs a set, list or group on the right')
            return _logic_not(r) if isinstance(op, ast.NotIn) else r
        if _is_container(a) or _is_container(b) or not (
                isinstance(a, sp.Basic) and isinstance(b, sp.Basic)):
            if isinstance(op, (ast.Eq, ast.NotEq)):
                same = _matrix(a) == _matrix(b) if _is_container(a) and _is_container(b) \
                    else a == b
                return sp.true if same == isinstance(op, ast.Eq) else sp.false
            raise CalcError('only numbers and expressions can be ordered')
        if isinstance(op, ast.Eq):
            return sp.Eq(a, b)
        if isinstance(op, ast.NotEq):
            return sp.Ne(a, b)
        func = {ast.Lt: sp.Lt, ast.LtE: sp.Le, ast.Gt: sp.Gt, ast.GtE: sp.Ge}[type(op)]
        return func(a, b)
    except CalcError:
        raise
    except (TypeError, ValueError) as exc:
        raise CalcError(f'cannot compare {sstr(a)} and {sstr(b)}: {exc}') from None


# ===========================================================================
# Output formatting
# ===========================================================================

def _is_huge_int(n):
    return abs(int(n)).bit_length() > MAX_PRINT_DIGITS * 3.32


def _huge_int_digits(n):
    """Number of decimal digits of a big integer, without converting it to text."""
    n = abs(int(n))
    with mpmath.workdps(30):
        d = int(mpmath.floor(mpmath.log10(mpmath.mpf(n)))) + 1
    if 10 ** (d - 1) > n:
        d -= 1
    elif 10 ** d <= n:
        d += 1
    return d


def _huge_int_float(n):
    return libmp.to_str(libmp.from_int(int(n), 60), 15)


class CalcPrinter(StrPrinter):
    def __init__(self):
        super().__init__({'full_prec': False})

    def _print_Integer(self, expr):
        if _is_huge_int(expr):
            return (f'{_huge_int_float(expr)} (approximation of a '
                    f'{_huge_int_digits(expr):,}-digit integer)')
        return super()._print_Integer(expr)

    def _print_Float(self, expr):
        dps = max(1, libmp.prec_to_dps(expr._prec))
        return libmp.to_str(expr._mpf_, dps, strip_zeros=True)

    def _print_BooleanTrue(self, expr):
        return 'true'

    def _print_BooleanFalse(self, expr):
        return 'false'

    def _print_bool(self, expr):
        return 'true' if expr else 'false'

    def _print_NoneType(self, expr):
        return 'none'

    def _print_str(self, expr):
        return str(expr)

    def _print_Dummy(self, expr):
        return expr.name

    def _print_Equality(self, expr):
        return f'{self._print(expr.lhs)} = {self._print(expr.rhs)}'

    def _print_Unequality(self, expr):
        return f'{self._print(expr.lhs)} != {self._print(expr.rhs)}'

    def _print_matrix(self, expr):
        rows = [[self._print(expr[i, j]) for j in range(expr.cols)] for i in range(expr.rows)]
        if expr.cols == 1:
            return '[' + ', '.join(r[0] for r in rows) + ']'
        return '[' + ', '.join('[' + ', '.join(r) + ']' for r in rows) + ']'

    _print_MatrixBase = _print_matrix
    _print_DenseMatrix = _print_matrix
    _print_MutableDenseMatrix = _print_matrix
    _print_ImmutableDenseMatrix = _print_matrix
    _print_ImmutableMatrix = _print_matrix
    _print_Matrix = _print_matrix

    def _print_Interval(self, expr):
        name = {(False, False): 'interval', (True, True): 'interval_open',
                (True, False): 'interval_lopen', (False, True): 'interval_ropen'}[
            (bool(expr.left_open) and expr.start.is_finite is not False,
             bool(expr.right_open) and expr.end.is_finite is not False)]
        return f'{name}({self._print(expr.start)}, {self._print(expr.end)})'

    def _print_Permutation(self, expr):
        cycles = expr.cyclic_form
        if not cycles:
            return '()'
        return ''.join('(' + ' '.join(str(i) for i in c) + ')' for c in cycles)

    def _print_PermutationGroup(self, expr):
        gens = ', '.join(self._print(g) for g in expr.generators)
        return f'group of order {expr.order()} generated by {gens}'

    def _print_Percent(self, expr):
        return _percent_text(expr.value)


_PRINTER = None


def sstr(value):
    """Exact text of a value, with ^ for powers."""
    global _PRINTER
    if _PRINTER is None:
        _PRINTER = CalcPrinter()
    if isinstance(value, Percent):
        return _percent_text(value.value)
    if isinstance(value, Labeled):
        return ', '.join(f'{k} = {sstr(v)}' for k, v in value.items)
    if isinstance(value, sp.Integer) and _is_huge_int(value):
        return _huge_int_float(value)
    return _PRINTER.doprint(value).replace('**', '^')


def _percent_text(value):
    v = sp.nsimplify(value) if isinstance(value, sp.Float) else value
    pct = v * 100
    if isinstance(pct, sp.Basic) and pct.is_Integer:
        return f'{pct}%'
    if isinstance(pct, sp.Basic) and pct.is_number:
        return sstr(_float(pct, STATE.precision)) + '%'
    return f'{sstr(pct)}%'


def _irrational_parts(expr):
    if not isinstance(expr, sp.Basic) or not getattr(expr, 'is_number', False):
        return False
    if isinstance(expr, sp.Float) or expr.is_Integer:
        return False
    if any(not r.is_Integer for r in expr.atoms(sp.Rational)):
        return True
    if expr.atoms(sp.NumberSymbol) or expr.atoms(sp.Function):
        return True
    if any(not p.exp.is_Integer for p in expr.atoms(sp.Pow)):
        return True
    return bool(expr.atoms(sp.Integral, sp.Sum, sp.Product, sp.Limit, sp.CRootOf,
                           sp.AlgebraicNumber))


def needs_approx(value, depth=0):
    if depth > 10:
        return False
    if isinstance(value, Percent):
        return False
    if isinstance(value, (list, tuple)):
        return any(needs_approx(v, depth + 1) for v in value)
    if isinstance(value, dict):
        return any(needs_approx(v, depth + 1) for v in value.values())
    if isinstance(value, sp.MatrixBase):
        return any(needs_approx(v, depth + 1) for v in value)
    if isinstance(value, sp.FiniteSet):
        return any(needs_approx(v, depth + 1) for v in value)
    if isinstance(value, sp.Basic) and isinstance(value, sp.Expr):
        return _irrational_parts(value)
    return False


def approx(value, digits, depth=0):
    if depth > 10:
        return value
    if isinstance(value, (list, tuple)):
        return type(value)(approx(v, digits, depth + 1) for v in value)
    if isinstance(value, dict):
        return {k: approx(v, digits, depth + 1) for k, v in value.items()}
    if isinstance(value, sp.MatrixBase):
        return value.applyfunc(lambda v: approx(v, digits, depth + 1))
    if isinstance(value, sp.FiniteSet):
        return sp.FiniteSet(*(approx(v, digits, depth + 1) for v in value))
    if isinstance(value, (sp.Expr, Relational)):
        try:
            return value.evalf(digits)
        except (TypeError, ValueError, AttributeError):
            return value
    return value


def _terminating(r):
    q = r.q
    for p in (2, 5):
        while q % p == 0:
            q //= p
    return q == 1


def to_decimals(value, digits, depth=0):
    """Show non-integer rationals as decimals (used when the input had decimals)."""
    if depth > 10:
        return value
    if isinstance(value, (list, tuple)):
        return type(value)(to_decimals(v, digits, depth + 1) for v in value)
    if isinstance(value, dict):
        return {k: to_decimals(v, digits, depth + 1) for k, v in value.items()}
    if isinstance(value, sp.MatrixBase):
        return value.applyfunc(lambda v: to_decimals(v, digits, depth + 1))
    if isinstance(value, sp.Basic) and not isinstance(value, (sp.Set, Boolean)) \
            and hasattr(value, 'atoms'):
        rationals = [r for r in value.atoms(sp.Rational) if not r.is_Integer]
        if rationals:
            if isinstance(value, sp.Rational):
                return _rational_decimal(value, digits)
            return value.xreplace({r: _rational_decimal(r, digits) for r in rationals})
    return value


def _rational_decimal(r, digits):
    if _terminating(r):
        k = 0
        q = r.q
        while q > 1:
            q = q // 2 if q % 2 == 0 else q // 5
            k += 1
        if k <= 100:
            return sp.Float(r, max(digits, len(str(abs(r.p * 10 ** k // r.q)))))
    return sp.Float(r, digits)


def _has_nonterminating(value, depth=0):
    if depth > 10:
        return False
    if isinstance(value, (list, tuple)):
        return any(_has_nonterminating(v, depth + 1) for v in value)
    if isinstance(value, dict):
        return any(_has_nonterminating(v, depth + 1) for v in value.values())
    if isinstance(value, sp.MatrixBase):
        return any(_has_nonterminating(v, depth + 1) for v in value)
    if isinstance(value, sp.Basic) and hasattr(value, 'atoms') and not isinstance(value, sp.Set):
        return any(not r.is_Integer and not _terminating(r) for r in value.atoms(sp.Rational))
    return False


class Formatter:
    def __init__(self, session, decimal_input=False):
        self.digits = session.precision
        self.numeric = session.numeric
        self.decimal = decimal_input
        self.approx_sign = _approx_sign()

    def parts(self, value):
        """(main text, relation of the approximation, approximation text or None)."""
        if isinstance(value, Percent):
            return _percent_text(value.value), None, None
        if isinstance(value, Labeled):
            return self.labeled(value), None, None
        if isinstance(value, Text):
            return str(value), None, None
        if isinstance(value, sp.Integer) and _is_huge_int(value):
            return (f'{_huge_int_digits(value):,}-digit integer', self.approx_sign,
                    _huge_int_float(value))
        if self.numeric:
            shown = approx(value, self.digits)
            return sstr(shown), None, None
        if self.decimal:
            shown = to_decimals(value, self.digits)
            exact_decimals = not _has_nonterminating(value)
            main = sstr(shown)
            if not exact_decimals:
                if needs_approx(shown):
                    return sstr(approx(value, self.digits)), None, None
                return main, None, None
            if needs_approx(shown):
                return main, self.approx_sign, sstr(approx(shown, self.digits))
            return main, None, None
        main = sstr(value)
        if not _wants_alt(value) or not needs_approx(value):
            return main, None, None
        if _all_rational(value) and not _has_nonterminating(value):
            return main, '=', sstr(to_decimals(value, self.digits))
        return main, self.approx_sign, sstr(approx(value, self.digits))

    def one(self, value):
        main, rel, alt = self.parts(value)
        if alt is None or self.numeric:
            return main
        return f'{main} {rel} {alt}'

    def labeled(self, value):
        items = []
        for k, v in value.items:
            text = self.one(v) if not _is_container(v) or self.numeric else sstr(v)
            items.append(f'{k} = {text}')
        return ', '.join(items)


def _all_rational(value, depth=0):
    """True if every number in value is rational (complex parts included)."""
    if depth > 10:
        return False
    if isinstance(value, (list, tuple)):
        return all(_all_rational(v, depth + 1) for v in value)
    if isinstance(value, sp.MatrixBase):
        return all(_all_rational(v, depth + 1) for v in value)
    if isinstance(value, sp.Basic) and getattr(value, 'is_number', False):
        if value.is_Rational:
            return True
        if len(value.args) > 4:
            return False
        re_part, im_part = value.as_real_imag()
        return bool(re_part.is_Rational and im_part.is_Rational)
    return True


def _wants_alt(value):
    """Decimal approximations are shown for numbers, lists and vectors, not 2-D matrices."""
    if isinstance(value, sp.MatrixBase):
        return value.cols == 1
    if isinstance(value, (list, tuple)):
        return not any(_is_container(v) for v in value)
    return not isinstance(value, (dict, sp.Set))


def _approx_sign():
    encoding = getattr(sys.stdout, 'encoding', None) or 'ascii'
    try:
        '≈'.encode(encoding)
        return '≈'
    except (UnicodeEncodeError, LookupError):
        return '~'


# ===========================================================================
# Statements: assignment, equations, systems, expressions
# ===========================================================================

class Statement:
    def __init__(self, text, tokens):
        self.text = text            # original text, for the echo
        self.tokens = tokens


class Output:
    """One printed result: `echo <sep> result`."""

    def __init__(self, echo, result='', kind='value', quiet_text=None, block=None,
                 main=None, rel=None, alt=None, same=False):
        self.echo = echo
        self.result = result
        self.kind = kind            # value | solution | assign | text
        self.quiet_text = quiet_text if quiet_text is not None else result
        self.block = block
        self.main = main
        self.rel = rel
        self.alt = alt
        self.same = same


def _statement_text(source, tokens):
    if not tokens:
        return ''
    return source[tokens[0].pos:tokens[-1].end].strip()


def _shorten(text, limit=60):
    return text if len(text) <= limit else text[:limit - 3] + '...'


def parse_python(src):
    try:
        return ast.parse(src, mode='eval')
    except SyntaxError as exc:
        raise CalcError(f'syntax error in {_shorten(src.strip())!r}'
                        f'{": " + exc.msg if exc.msg and exc.msg != "invalid syntax" else ""}'
                        ) from None
    except (RecursionError, MemoryError, ValueError):
        raise CalcError('expression is too complex to parse') from None


def _undefined_functions(trees, session):
    """Single-letter names used as f(x, ...) with plain variable arguments are
    undefined functions (for differential equations and recurrences); other
    single-letter calls such as x(x + 1) are multiplications."""
    known = set(session.vars) | set(session.funcs) | set(FUNCTIONS) | set(CONSTANTS)
    found = set()
    for tree in trees:
        for node in ast.walk(tree):
            if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                    and len(node.func.id) == 1 and node.func.id not in known and node.args
                    and all(isinstance(a, ast.Name) and a.id not in known for a in node.args)):
                found.add(node.func.id)
    return frozenset(found)


def _decimal_input(tokens):
    for t in tokens:
        if t.kind == 'number' and not t.text[:2].lower() in ('0x', '0b', '0o') and (
                '.' in t.text or 'e' in t.text.lower()):
            return True
    return False


def run_line(line, session):
    """Evaluate one input line; return a list of Output objects."""
    line = line.strip()
    if not line:
        return []
    if len(line) > MAX_INPUT_CHARS:
        raise CalcError(f'input longer than {MAX_INPUT_CHARS} characters')
    source, tokens = tokenize(line)
    _check_brackets(tokens)
    tokens = _rewrite_primes(tokens)
    statements = []
    for part in _split_top(tokens, ';'):
        if part:
            statements.append(Statement(_statement_text(source, part) if part[0].pos >= 0
                                        else line, part))
    if not statements:
        return []
    decimal = _decimal_input(tokens)
    fmt = Formatter(session, decimal)

    parsed = [_parse_statement(st) for st in statements]
    trees = [t for p in parsed for t in p['trees']]
    undef = _undefined_functions(trees, session)

    equations = [p for p in parsed if p['kind'] == 'equation']
    if len(parsed) > 1 and len(equations) == len(parsed):
        return [_solve_system(line, parsed, session, fmt, undef)]

    outputs = []
    for st, p in zip(statements, parsed):
        out = _run_statement(st, p, session, fmt, undef)
        if out is not None:
            outputs.append(out)
    if len(outputs) > 1:
        shown = [o for o in outputs if o.kind != 'assign']
        if shown:
            outputs = shown
    return outputs


def _parse_statement(st):
    tokens = st.tokens
    assign = _split_top(tokens, ':=')
    if len(assign) > 2:
        raise CalcError('more than one :=')
    if len(assign) == 2:
        lhs, rhs = assign
        name, params = _assignment_target(lhs)
        src = rewrite(rhs)
        return {'kind': 'assign', 'name': name, 'params': params, 'src': src,
                'trees': [parse_python(src)]}
    sides = _split_top(tokens, '=')
    if len(sides) > 2:
        raise CalcError('more than one "=" (use == inside conditions)')
    if len(sides) == 2:
        lhs, rhs = sides
        if not lhs:
            raise CalcError('nothing before "="')
        if not rhs:
            src = rewrite(lhs)
            return {'kind': 'expr', 'src': src, 'trees': [parse_python(src)], 'trailing_eq': True}
        lsrc, rsrc = rewrite(lhs), rewrite(rhs)
        return {'kind': 'equation', 'lsrc': lsrc, 'rsrc': rsrc,
                'trees': [parse_python(lsrc), parse_python(rsrc)]}
    src = rewrite(tokens)
    return {'kind': 'expr', 'src': src, 'trees': [parse_python(src)]}


def _assignment_target(tokens):
    if not tokens or tokens[0].kind != 'name':
        raise CalcError('left side of := must be a name such as r or f(x)')
    name = tokens[0].text
    if name in FUNCTIONS or name in CONSTANTS or name in _KEYWORD_OPS | _KEYWORD_VALUES:
        raise CalcError(f'{name} is a built-in name and cannot be redefined')
    if len(tokens) == 1:
        return name, None
    if not (tokens[1].is_op('(') and tokens[-1].is_op(')')):
        raise CalcError('left side of := must be a name such as r or f(x)')
    params = []
    inner = tokens[2:-1]
    for i, t in enumerate(inner):
        if i % 2 == 0:
            if t.kind != 'name' or t.text in FUNCTIONS or t.text in CONSTANTS:
                raise CalcError('function parameters must be variable names')
            params.append(t.text)
        elif not t.is_op(','):
            raise CalcError('function parameters must be separated by commas')
    if not params or len(set(params)) != len(params):
        raise CalcError('function parameters must be distinct names')
    return name, params


def _evaluate(src, tree, session, undef, local=None):
    try:
        value = Evaluator(session, src, undef, local).eval(tree)
    except RecursionError:
        raise CalcError('expression is nested too deeply') from None
    except MemoryError:
        raise CalcError('out of memory') from None
    return normalize(value)


def _sep(echo):
    return ' = ' if any(c.isspace() for c in echo) else '='


def _run_statement(st, p, session, fmt, undef):
    echo = st.text
    if p['kind'] == 'assign':
        if p['params'] is None:
            value = _unwrap(_evaluate(p['src'], p['trees'][0], session, undef))
            session.vars[p['name']] = value
            text = fmt.one(value)
            return Output(echo, f'{p["name"]} := {text}', 'assign', quiet_text=text)
        local = {name: sp.Symbol(name) for name in p['params']}
        body = _unwrap(_evaluate(p['src'], p['trees'][0], session, undef, local))
        params = tuple(sp.Symbol(name) for name in p['params'])
        session.funcs[p['name']] = (params, body)
        session.vars.pop(p['name'], None)
        text = f'{p["name"]}({", ".join(p["params"])}) := {sstr(body)}'
        return Output(echo, text, 'assign', quiet_text=sstr(body))
    if p['kind'] == 'equation':
        lhs = _unwrap(_evaluate(p['lsrc'], p['trees'][0], session, undef))
        rhs = _unwrap(_evaluate(p['rsrc'], p['trees'][1], session, undef))
        text = solve_equation(lhs, rhs, fmt)
        return Output(echo, text, 'solution')
    if p.get('trailing_eq'):
        echo = echo.rstrip()
        if echo.endswith('='):
            echo = echo[:-1].rstrip()
    value = _evaluate(p['src'], p['trees'][0], session, undef)
    if type(value) is str:
        raise CalcError('quoted text is only allowed as a function argument, e.g. len("abc")')
    if isinstance(value, sp.Expr) and value.is_number and value.has(sp.I) \
            and not value.has(sp.Float) and sp.count_ops(value) < 50:
        value = sp.expand(value)
    top = p['trees'][0].body
    if isinstance(top, ast.Call) and isinstance(top.func, ast.Name):
        info = FUNCTIONS.get(top.func.id)
        if info is not None and info.exact and fmt.decimal:
            fmt = Formatter(session, False)
    from_library = (isinstance(top, ast.Call) and isinstance(top.func, ast.Name)
                    and top.func.id in FUNCTIONS and top.func.id != 'Eq')
    if not from_library and isinstance(value, (Relational, sp.And, sp.Or)) and not isinstance(
            value, (sp.Equality, sp.Unequality)) and _real_free_symbols(value):
        return Output(echo, solve_inequality(value, fmt), 'solution')
    if not from_library and isinstance(value, sp.Equality) and _real_free_symbols(value):
        return Output(echo, solve_equation(value.lhs, value.rhs, fmt), 'solution')
    if isinstance(value, sp.Basic) and value in (sp.nan, sp.zoo) and not isinstance(top, ast.Name):
        raise CalcError('undefined result' + (' (complex infinity)' if value == sp.zoo else ''))
    if value is not None and not isinstance(value, (Labeled, Text, Percent)):
        session.vars['ans'] = value
    if isinstance(value, Text) and '\n' in value:
        return Output(echo, '', 'text', quiet_text=str(value), block=str(value))
    main, rel, alt = fmt.parts(value)
    quiet = main if alt is None else f'{main} {rel} {alt}'
    same = alt is not None and _same_text(main, echo)
    return Output(echo, kind='value', quiet_text=quiet, main=main, rel=rel, alt=alt, same=same)


def _same_text(result, echo):
    norm = lambda s: re.sub(r'\s+', '', s).replace('**', '^')
    return norm(result) == norm(echo)


def _real_free_symbols(value):
    return [s for s in value.free_symbols if not _is_random(s)]


def _is_random(s):
    return type(s).__name__ == 'RandomSymbol'


# --- solving -----------------------------------------------------------------

_PREFERRED_VARS = ('x', 'y', 'z', 't', 'n')


def _choose_vars(expr):
    syms = sorted((s for s in expr.free_symbols if isinstance(s, sp.Symbol)),
                  key=lambda s: s.name)
    if len(syms) <= 1:
        return syms
    for name in _PREFERRED_VARS:
        for s in syms:
            if s.name == name:
                return [s]
    return syms


def _has_ode(expr):
    return any(isinstance(d.expr, sp.core.function.AppliedUndef) or
               d.expr.atoms(sp.core.function.AppliedUndef) for d in expr.atoms(sp.Derivative))


def _undef_calls(expr):
    return expr.atoms(sp.core.function.AppliedUndef)


def solve_equation(lhs, rhs, fmt, ics=None):
    if _is_container(lhs) or _is_container(rhs):
        lm, rm = _matrix(lhs), _matrix(rhs)
        if lm.shape != rm.shape:
            raise CalcError('both sides of a matrix equation must have the same shape')
        return _solve_many([a - b for a, b in zip(lm, rm)], fmt)
    if not (isinstance(lhs, sp.Expr) and isinstance(rhs, sp.Expr)):
        if isinstance(lhs, sp.Basic) and isinstance(rhs, sp.Basic):
            same = lhs == rhs
            return 'true' if same else 'false'
        raise CalcError('both sides of an equation must be numbers or expressions')
    expr = lhs - rhs
    if _has_ode(expr):
        return _solve_ode(sp.Eq(lhs, rhs), ics, fmt)
    undef = _undef_calls(expr)
    if undef:
        return _solve_recurrence(expr, undef, ics, fmt)
    if not _real_free_symbols(expr):
        return _check_equality(lhs, rhs, fmt)
    variables = _choose_vars(expr)
    if len(variables) > 1:
        return _solve_many([expr], fmt, variables)
    v = variables[0]
    others = expr.free_symbols - {v}
    if others:
        sols = sp.solve(expr, v)
        if not sols:
            return 'no solution'
        return ' or '.join(f'{sstr(v)} = {fmt.one(s)}' for s in sols)
    return _solveset_text(expr, v, fmt)


def _check_equality(lhs, rhs, fmt):
    diff = sp.simplify(lhs - rhs)
    equal = diff.is_zero
    if equal is None:
        equal = diff.equals(0)
    if equal is True:
        return 'true'
    if equal is False:
        return f'false (left side = {fmt.one(lhs)})'
    return 'could not decide'


def _solveset_text(expr, v, fmt):
    s = sp.solveset(expr, v, sp.S.Reals)
    if s == sp.S.EmptySet:
        c = sp.solveset(expr, v, sp.S.Complexes)
        if isinstance(c, sp.FiniteSet) and c:
            return 'no real solution; complex: ' + _set_text(v, c, fmt)
        return 'no solution'
    return _set_text(v, s, fmt)


def _set_text(v, s, fmt):
    name = sstr(v)
    if s == sp.S.Reals:
        return f'true for every real {name}'
    if s == sp.S.EmptySet:
        return 'no solution'
    if isinstance(s, sp.FiniteSet):
        items = list(s)
        try:
            items.sort(key=lambda a: (sp.re(a).evalf(), sp.im(a).evalf()))
        except TypeError:
            items.sort(key=sp.default_sort_key)
        return ' or '.join(f'{name} = {fmt.one(a)}' for a in items)
    if isinstance(s, sp.Interval):
        return _interval_text(name, s, fmt)
    if isinstance(s, sp.Union):
        return ' or '.join(_set_text(v, part, fmt) for part in s.args)
    if isinstance(s, sp.ImageSet):
        lam = s.lamda
        var = lam.variables[0]
        n = sp.Symbol('n' if name != 'n' else 'k')
        body = lam.expr.xreplace({var: n})
        return f'{name} = {sstr(body)} ({sstr(n)} integer)'
    if isinstance(s, sp.Complement) and s.args[0] == sp.S.Reals and isinstance(
            s.args[1], sp.FiniteSet):
        return ' and '.join(f'{name} != {fmt.one(a)}' for a in s.args[1])
    if isinstance(s, sp.ConditionSet):
        return 'no exact solution found; try nsolve(f, x, start) for a numeric one'
    return f'{name} in {sstr(s)}'


def _interval_text(name, iv, fmt):
    a, b = iv.start, iv.end
    lo = '<' if iv.left_open else '<='
    ro = '<' if iv.right_open else '<='
    if a == -sp.oo and b == sp.oo:
        return f'true for every real {name}'
    if a == -sp.oo:
        return f'{name} {ro} {fmt.one(b)}'
    if b == sp.oo:
        return f'{name} {">" if iv.left_open else ">="} {fmt.one(a)}'
    return f'{fmt.one(a)} {lo} {name} {ro} {fmt.one(b)}'


def solve_inequality(rel, fmt):
    syms = _real_free_symbols(rel)
    if len(syms) != 1:
        return sstr(rel)
    v = syms[0]
    try:
        s = sp.solveset(rel, v, sp.S.Reals)
    except (NotImplementedError, ValueError, TypeError):
        try:
            return sstr(sp.reduce_inequalities(rel, [v]))
        except (NotImplementedError, ValueError, TypeError) as exc:
            raise CalcError(f'could not solve the inequality: {exc}') from None
    return _set_text(v, s, fmt)


def _solve_many(exprs, fmt, variables=None):
    if variables is None:
        syms = set()
        for e in exprs:
            syms |= set(_real_free_symbols(e))
        variables = sorted(syms, key=lambda s: s.name)
    if not variables:
        ok = all(sp.simplify(e) == 0 for e in exprs)
        return 'true' if ok else 'false'
    sols = sp.solve(exprs, variables, dict=True)
    if not sols:
        return 'no solution'
    texts = []
    for sol in sols:
        parts = [f'{sstr(k)} = {fmt.one(v)}' for k, v in
                 sorted(sol.items(), key=lambda kv: kv[0].name)]
        texts.append(', '.join(parts))
    if len(texts) == 1:
        return texts[0]
    return ' or '.join(f'({t})' for t in texts)


def _solve_system(line, parsed, session, fmt, undef):
    pairs = []
    for p in parsed:
        lhs = _unwrap(_evaluate(p['lsrc'], p['trees'][0], session, undef))
        rhs = _unwrap(_evaluate(p['rsrc'], p['trees'][1], session, undef))
        pairs.append((lhs, rhs))
    exprs_with_ode = [(l, r) for l, r in pairs
                      if isinstance(l, sp.Expr) and isinstance(r, sp.Expr) and _has_ode(l - r)]
    undef_eqs = [(l, r) for l, r in pairs if isinstance(l, sp.Expr) and isinstance(r, sp.Expr)
                 and not _has_ode(l - r) and _undef_calls(l - r)
                 and not _is_initial_condition(l)]
    initial = [(l, r) for l, r in pairs if isinstance(l, sp.Basic) and _is_initial_condition(l)]
    if (exprs_with_ode or undef_eqs) and initial:
        main = exprs_with_ode or undef_eqs
        if len(main) != 1 or len(main) + len(initial) != len(pairs):
            raise CalcError('give one differential equation or recurrence plus initial values')
        ics = {l: r for l, r in initial}
        l, r = main[0]
        return Output(line, solve_equation(l, r, fmt, ics), 'solution')
    exprs = []
    for l, r in pairs:
        if _is_container(l) or _is_container(r):
            lm, rm = _matrix(l), _matrix(r)
            exprs += [a - b for a, b in zip(lm, rm)]
        else:
            exprs.append(_expr(l) - _expr(r))
    return Output(line, _solve_many(exprs, fmt), 'solution')


def _is_initial_condition(lhs):
    if isinstance(lhs, sp.core.function.AppliedUndef):
        return all(a.is_number for a in lhs.args)
    if isinstance(lhs, sp.Subs):
        return all(p.is_number for p in lhs.point)
    return False


def _solve_ode(eq, ics, fmt):
    funcs = sorted({f for d in eq.atoms(sp.Derivative)
                    for f in d.atoms(sp.core.function.AppliedUndef)}, key=sp.default_sort_key)
    if len(funcs) != 1:
        raise CalcError('one unknown function is supported, such as y(x)')
    f = funcs[0]
    try:
        sol = sp.dsolve(eq, f, ics=ics) if ics else sp.dsolve(eq, f)
    except NotImplementedError as exc:
        raise CalcError(f'could not solve the differential equation: {exc}') from None
    sols = sol if isinstance(sol, list) else [sol]
    return ' or '.join(sstr(s) for s in sols)


def _solve_recurrence(expr, undef, ics, fmt):
    names = {type(u) for u in undef}
    if len(names) != 1:
        raise CalcError('one unknown sequence is supported, such as a(n)')
    plain = [u for u in undef if all(isinstance(a, sp.Symbol) for a in u.args)]
    if not plain:
        raise CalcError('write the recurrence with a(n), a(n+1), ...')
    target = plain[0]
    try:
        sol = sp.rsolve(expr, target, ics) if ics else sp.rsolve(expr, target)
    except (NotImplementedError, ValueError) as exc:
        raise CalcError(f'could not solve the recurrence: {exc}') from None
    if sol is None:
        raise CalcError('could not solve the recurrence')
    return f'{sstr(target)} = {sstr(sol)}'


# ===========================================================================
# Running with a timeout
# ===========================================================================

def run_with_timeout(seconds, func):
    """Run func; interrupt it after seconds (Python-level code only)."""
    if not seconds:
        return func()
    fired = threading.Event()

    def on_timeout():
        fired.set()
        _thread.interrupt_main()

    timer = threading.Timer(seconds, on_timeout)
    timer.daemon = True
    try:
        timer.start()
        try:
            return func()
        finally:
            timer.cancel()
            timer.join()
            if fired.is_set():
                for _ in range(100_000):  # let the pending interrupt surface here
                    pass
                raise CalcError(f'timed out after {seconds:g} s (change the limit with -t)')
    except KeyboardInterrupt:
        if fired.is_set():
            raise CalcError(f'timed out after {seconds:g} s (change the limit with -t)') \
                from None
        raise


# ===========================================================================
# Command line
# ===========================================================================

_FLAG_OPTIONS = {'-h', '--help', '-V', '--version', '-n', '--numeric', '-q', '--quiet',
                 '-l', '--list'}
_VALUE_OPTIONS = {'-p', '--precision', '-t', '--timeout'}


def split_argv(argv):
    """Options come first; the first word that is not a known option starts the
    expression, so `calc -x + 1` works. `--` ends the options explicitly."""
    i = 0
    while i < len(argv):
        a = argv[i]
        if a == '--':
            return argv[:i], argv[i + 1:]
        if a in _FLAG_OPTIONS:
            i += 1
        elif a in _VALUE_OPTIONS:
            i += 2
        elif a.startswith('--') and a.split('=', 1)[0] in _VALUE_OPTIONS:
            i += 1
        elif re.fullmatch(r'-[nqVhl]{2,}', a):
            i += 1
        elif re.match(r'--[A-Za-z]', a):
            i += 1  # unknown long option: let argparse report it
        else:
            break
    return argv[:i], argv[i:]


EPILOG = '''\
examples:
  calc 5 + 5                     5 + 5 = 10
  calc 5+5                       5+5=10
  calc '2x + 3 = 7'              2x + 3 = 7  =>  x = 2
  calc 'x^2 - 5x + 6 = 0'        x^2 - 5x + 6 = 0  =>  x = 2 or x = 3
  calc '3x - 1 > 5'              3x - 1 > 5  =>  x > 2
  calc 'x + y = 3; x - y = 1'    ...  =>  x = 2, y = 1
  calc 'diff(x^3, x)'            diff(x^3, x) = 3*x^2
  calc 'integrate(x^2, x, 0, 3)' integrate(x^2, x, 0, 3) = 9
  calc 'sin(30°)'                sin(30°)=1/2=0.5
  calc 'r := 2; pi r^2'          pi r^2 = 4*pi ≈ 12.5663706143592
  calc                           interactive mode (quit with Ctrl+D or quit)

Quote the expression when it contains * ( ) < > | & ; or spaces you want to
keep: the shell would otherwise expand or interpret them.
Run calc --list for all functions, calc --list WORD to search.'''


def build_parser():
    parser = argparse.ArgumentParser(
        prog='calc', usage='calc [options] [expression ...]',
        description='Calculator and computer algebra: arithmetic, equations, inequalities '
                    'and functions from many areas of mathematics.',
        epilog=EPILOG, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('-n', '--numeric', action='store_true',
                        help='show decimal approximations instead of exact results')
    parser.add_argument('-p', '--precision', type=int, default=DEFAULT_PRECISION, metavar='N',
                        help=f'significant digits for approximations (1-{MAX_PRECISION}, '
                             f'default {DEFAULT_PRECISION})')
    parser.add_argument('-q', '--quiet', action='store_true',
                        help='print only the result, without the expression')
    parser.add_argument('-t', '--timeout', type=float, default=DEFAULT_TIMEOUT, metavar='SEC',
                        help=f'time limit per statement in seconds, 0 = none '
                             f'(default {DEFAULT_TIMEOUT:g})')
    parser.add_argument('-l', '--list', action='store_true',
                        help='list functions; words after it filter the list')
    parser.add_argument('-V', '--version', action='version', version=f'calc {__version__}')
    return parser


def print_function_list(words, out=sys.stdout):
    words = [w.lower() for w in words]
    shown = 0
    for area, title in AREAS.items():
        infos = sorted((i for i in FUNCTIONS.values() if i.area == area and i.primary),
                       key=lambda i: i.name)
        lines = []
        for info in infos:
            aliases = sorted(n for n, i in FUNCTIONS.items()
                             if i.func is info.func and not i.primary)
            hay = ' '.join([info.name, info.signature, info.doc, title, area] + aliases).lower()
            if words and not all(w in hay for w in words):
                continue
            alias_text = f' (also {", ".join(aliases)})' if aliases else ''
            lines.append(f'  {info.signature:<34} {info.doc}{alias_text}')
            if info.example:
                lines.append(f'  {"":<34}   calc \'{info.example}\'  ->  {info.expected}')
            shown += 1
        if lines:
            print(f'\n{title}', file=out)
            print('\n'.join(lines), file=out)
    if not shown:
        print('no matching functions', file=out)
        return 1
    print('\nConstants: pi e E I oo golden euler_gamma true false Reals Integers Naturals '
          'Naturals0 Rationals Complexes EmptySet', file=out)
    return 0


def format_output(out, quiet):
    """echo = result, spaced like the input: `5 + 5 = 10` or `5+5=10`."""
    if out.kind == 'text':
        block = out.block.rstrip('\n')
        return block if quiet else f'{out.echo}\n{block}'
    if quiet:
        return out.quiet_text
    if out.kind == 'solution':
        return f'{out.echo}  =>  {out.result}'
    if out.kind == 'assign':
        return out.result
    spaced = any(c.isspace() for c in out.echo)

    def op(symbol):
        return f' {symbol} ' if spaced else symbol

    if out.same:
        return f'{out.echo}{op(out.rel)}{out.alt}'
    if out.alt is None and _same_text(out.main, out.echo):
        return out.echo
    text = f'{out.echo}{op("=")}{out.main}'
    if out.alt is not None:
        text += f'{op(out.rel)}{out.alt}'
    return text


def execute(line, session, quiet, stream=None):
    """Evaluate a line and print its results. Return True on success."""
    stream = stream or sys.stdout
    STATE.precision = session.precision
    STATE.numeric = session.numeric

    def work():
        outputs = run_line(line, session)
        return [format_output(o, quiet) for o in outputs]

    try:
        texts = run_with_timeout(session.timeout, work)
    except CalcError as exc:
        print(f'calc: {exc}', file=sys.stderr)
        return False
    except (RecursionError, MemoryError):
        print('calc: expression is too complex', file=sys.stderr)
        return False
    except Exception as exc:  # a bug or an unexpected SymPy error: report, do not crash
        print(f'calc: internal error ({type(exc).__name__}): {exc}', file=sys.stderr)
        return False
    for text in texts:
        print(text, file=stream)
    return True


def repl(session, quiet):
    try:
        import readline  # noqa: F401  (line editing and history on POSIX)
    except ImportError:
        pass
    print(f'calc {__version__} - type an expression, "help", or "quit".')
    ok = True
    while True:
        try:
            line = input('calc> ')
        except EOFError:
            print()
            return 0
        except KeyboardInterrupt:
            print()
            continue
        cmd = line.strip()
        if cmd in ('quit', 'exit'):
            return 0
        if cmd == 'help':
            print(EPILOG)
            continue
        if cmd == 'vars':
            for name, value in sorted(session.vars.items()):
                print(f'{name} := {sstr(value)}')
            for name, (params, body) in sorted(session.funcs.items()):
                print(f'{name}({", ".join(sstr(p) for p in params)}) := {sstr(body)}')
            continue
        if cmd == 'clear':
            session.vars.clear()
            session.funcs.clear()
            continue
        if cmd.startswith('list'):
            print_function_list(cmd.split()[1:])
            continue
        try:
            ok = execute(line, session, quiet) and ok
        except KeyboardInterrupt:
            print('\ninterrupted')


def run_stream(stream, session, quiet):
    ok = True
    for raw in stream:
        line = raw.strip()
        if not line or line.startswith('#'):
            continue
        ok = execute(line, session, quiet) and ok
    return 0 if ok else 1


def sympy_version():
    return tuple(int(p) for p in re.findall(r'\d+', sp.__version__)[:2])


def _check_sympy():
    if sp is None:
        print('calc: SymPy is not installed. Debian/Ubuntu: sudo apt install python3-sympy; '
              'Arch: sudo pacman -S python-sympy; Windows: py -3 -m pip install --user sympy',
              file=sys.stderr)
        return False
    version = sympy_version()
    if version < MIN_SYMPY:
        print(f'calc: SymPy {".".join(map(str, MIN_SYMPY))} or newer is required '
              f'(found {sp.__version__}).', file=sys.stderr)
        return False
    return True


def setup():
    """Initialize SymPy-dependent globals."""
    CONSTANTS.clear()
    CONSTANTS.update(_constants())
    # Library deprecation notices are for developers, not for calculator output.
    warnings.filterwarnings('ignore', category=DeprecationWarning)
    if hasattr(sys, 'set_int_max_str_digits'):
        sys.set_int_max_str_digits(max(MAX_PRINT_DIGITS + 100, 4300))


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    option_args, expression_args = split_argv(argv)
    args = build_parser().parse_args(option_args)
    if not 1 <= args.precision <= MAX_PRECISION:
        print(f'calc: precision must be between 1 and {MAX_PRECISION}', file=sys.stderr)
        return 2
    if args.timeout < 0 or not math.isfinite(args.timeout):
        print('calc: timeout must be 0 or a positive number of seconds', file=sys.stderr)
        return 2
    if not _check_sympy():
        return 1
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors='replace')
        except (AttributeError, ValueError):
            pass
    setup()
    session = Session(args.precision, args.numeric, args.timeout)
    try:
        if args.list:
            return print_function_list(expression_args)
        if expression_args:
            return 0 if execute(' '.join(expression_args), session, args.quiet) else 1
        if sys.stdin is not None and sys.stdin.isatty():
            return repl(session, args.quiet)
        return run_stream(sys.stdin, session, args.quiet)
    except KeyboardInterrupt:
        print('\ncalc: interrupted', file=sys.stderr)
        return 130
    except BrokenPipeError:
        try:
            sys.stdout = open(os.devnull, 'w')
        except OSError:
            pass
        return 1


if __name__ == '__main__':
    sys.exit(main())
