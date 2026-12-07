"""Tests for calc. Run from this directory: python3 -m unittest -v test_calc"""

import contextlib
import io
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

import calc

SCRIPT = Path(calc.__file__).resolve()

if calc.sp is None:
    raise unittest.SkipTest('SymPy is not installed')

calc.setup()
SYMPY = calc.sympy_version()


def approx_sign(text):
    """Expected strings use ≈; calc prints ~ when stdout cannot encode it."""
    return text.replace('≈', calc._approx_sign())


def run(line, quiet=False, numeric=False, precision=15, session=None, timeout=60):
    """Evaluate a line in-process: (success, stdout text, stderr text)."""
    session = session or calc.Session(precision, numeric, timeout)
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stderr(err):
        ok = calc.execute(line, session, quiet, out)
    return ok, out.getvalue().rstrip('\n'), err.getvalue().strip()


def cli(*args, stdin='', timeout=120, encoding='utf-8'):
    env = dict(os.environ, PYTHONIOENCODING=encoding)
    return subprocess.run([sys.executable, str(SCRIPT), *args], input=stdin,
                          capture_output=True, text=True, encoding='utf-8', errors='replace',
                          timeout=timeout, env=env)


class RegistryTests(unittest.TestCase):
    def test_examples_print_their_expected_result(self):
        """Every documented example prints exactly what --list says it prints."""
        seen = set()
        for info in sorted(calc.FUNCTIONS.values(), key=lambda i: i.name):
            if id(info) in seen or info.example is None or info.expected is None:
                continue
            seen.add(id(info))
            if info.name in ('galois_group', 'solvable_by_radicals') and SYMPY < (1, 12):
                continue
            with self.subTest(function=info.name, example=info.example):
                ok, out, err = run(info.example, quiet=True)
                self.assertTrue(ok, err)
                self.assertEqual(out, approx_sign(info.expected))

    def test_functions_are_documented(self):
        for name, info in calc.FUNCTIONS.items():
            with self.subTest(function=name):
                self.assertFalse(name.startswith('_'))
                self.assertIn(info.area, calc.AREAS)
                self.assertTrue(info.doc)
                if info.primary:  # aliases share the documentation of their target
                    self.assertTrue(info.signature.startswith(name), info.signature)

    def test_galois_group_reports_old_sympy(self):
        ok, out, err = run('galois_group(x^4 - 2, x)', quiet=True)
        if SYMPY >= (1, 12):
            self.assertEqual((ok, out), (True, 'D4'))
        else:
            self.assertFalse(ok)
            self.assertIn('SymPy 1.12', err)


class FormatTests(unittest.TestCase):
    def check(self, line, expected, **kw):
        ok, out, err = run(line, **kw)
        self.assertTrue(ok, err)
        self.assertEqual(out, approx_sign(expected))

    def test_spacing_follows_the_input(self):
        self.check('5 + 5', '5 + 5 = 10')
        self.check('5+5', '5+5=10')
        self.check('5 + 5 =', '5 + 5 = 10')
        self.check('5+5=', '5+5=10')

    def test_exact_and_approximate_results(self):
        self.check('1/3', '1/3≈0.333333333333333')
        self.check('1/3 + 1/6', '1/3 + 1/6 = 1/2 = 0.5')
        self.check('7/2', '7/2=3.5')
        self.check('sqrt(8)', 'sqrt(8)=2*sqrt(2)≈2.82842712474619')
        self.check('2^10', '2^10=1024')

    def test_decimal_input_gives_decimal_output(self):
        self.check('0.1 + 0.2', '0.1 + 0.2 = 0.3')
        self.check('1.1 * 3', '1.1 * 3 = 3.3')
        self.check('0.5 + 1/3', '0.5 + 1/3 = 0.833333333333333')

    def test_postfix_and_unicode_operators(self):
        self.check('10!', '10!=3628800')
        self.check('50% of 200', '50% of 200 = 100')
        self.check('20% * 5', '20% * 5 = 1')
        self.check('17 % 5', '17 % 5 = 2')
        self.check('sin(30°)', 'sin(30°)=1/2=0.5')
        self.check('2 × 3 ÷ 4', '2 * 3 / 4 = 3/2 = 1.5')
        self.check('√16 + ∛27 + ∜16', '√16 + ∛27 + ∜16 = 9')
        self.check('2³', '2^3=8')

    def test_implicit_multiplication_and_complex_numbers(self):
        self.check('2(3+4)', '2(3+4)=14')
        self.check('(1+2i)(3-i)', '(1+2i)(3-i)=5 + 5*I')
        self.check('e^(i pi)', 'e^(i pi) = -1')

    def test_quiet_numeric_and_precision(self):
        self.check('1/3', '1/3 ≈ 0.333333333333333', quiet=True)
        self.check('sqrt(2)', '1.4142135623731', quiet=True, numeric=True)
        self.check('pi', '3.1415926535897932384626433832795', quiet=True, numeric=True,
                   precision=32)

    def test_symbolic_result_equal_to_input_is_printed_once(self):
        self.check('sin(x)', 'sin(x)')


class AlgebraTests(unittest.TestCase):
    def check(self, line, expected):
        ok, out, err = run(line, quiet=True)
        self.assertTrue(ok, err)
        self.assertEqual(out, approx_sign(expected))

    def test_equations(self):
        self.check('2x + 3 = 7', 'x = 2')
        self.check('x^2 - 5x + 6 = 0', 'x = 2 or x = 3')
        self.check('x^2 = -1', 'no real solution; complex: x = -I or x = I')
        self.check('sin(x) = 0', 'x = 2*pi*n (n integer) or x = 2*pi*n + pi (n integer)')

    def test_numeric_equalities_are_checked(self):
        self.check('2 + 2 = 4', 'true')
        self.check('2 + 2 = 5', 'false (left side = 4)')

    def test_inequalities_and_systems(self):
        self.check('3x - 1 > 5', 'x > 2')
        self.check('x^2 > 4', 'x < -2 or x > 2')
        self.check('x + y = 3; x - y = 1', 'x = 2, y = 1')

    def test_differential_equations_and_recurrences(self):
        self.check("y'' + y = 0", 'y(x) = C1*sin(x) + C2*cos(x)')
        self.check("y' = y; y(0) = 2", 'y(x) = 2*exp(x)')
        self.check('a(n) = 2a(n-1); a(0) = 3', 'a(n) = 3*2^n')

    def test_library_equations_are_results_not_problems(self):
        self.check('line([0, 1], [2, 5])', 'y = 2*x + 1')
        self.check('circle([1, -2], 3)', '(x - 1)^2 + (y + 2)^2 = 9')


class SessionTests(unittest.TestCase):
    def test_variables_functions_and_ans(self):
        session = calc.Session(timeout=60)
        self.assertTrue(run('a := 3', session=session)[0])
        self.assertEqual(run('a^2', quiet=True, session=session)[1], '9')
        self.assertEqual(run('ans + 1', quiet=True, session=session)[1], '10')
        self.assertTrue(run('f(x) := x^2 + 1', session=session)[0])
        self.assertEqual(run('f(3)', quiet=True, session=session)[1], '10')

    def test_statements_on_one_line(self):
        self.assertEqual(run('r := 2; pi r^2', quiet=True)[1].split('\n')[-1],
                         approx_sign('4*pi ≈ 12.5663706143592'))

    def test_i_is_the_imaginary_unit_not_an_index(self):
        ok, _, err = run('sum(i^2, i, 1, 10)')
        self.assertFalse(ok)
        self.assertIn('i is a constant', err)
        self.assertEqual(run('sum(k^2, k, 1, 10)', quiet=True)[1], '385')


class SecurityTests(unittest.TestCase):
    """No path from input to Python's eval, attributes, imports or the file system."""

    REJECTED = [
        '__import__("os")', '__builtins__', '().__class__', 'x.__class__', '(1).real',
        'lambda: 1', '[x for x in [1]]', '{x: 1 for x in [1]}', 'import os',
        'open("calc-test-file", "w")', 'eval("1")', 'exec("1")', 'compile("1", "", "eval")',
        'getattr(1, "real")', 'globals()', 'vars()', 'type(1)', 'print(1)',
        'sympify("1")', 'simplify("x + 1")', 'factor("__import__(\'os\')")',
        'round(x=1)', 'max(**{})', 'f(*[1, 2])', 'yield 1', 'await x',
        'a := __import__', 'f(x) := __import__("os")', '"abc"', '"a" + "b"',
        'from_base("__import__", 36)',
    ]

    def test_dangerous_inputs_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            cwd = os.getcwd()
            os.chdir(tmp)
            try:
                for line in self.REJECTED:
                    with self.subTest(line=line):
                        ok, out, err = run(line)
                        self.assertFalse(ok, out)
                        self.assertTrue(err.startswith('calc: '), err)
                self.assertEqual(os.listdir(tmp), [])
            finally:
                os.chdir(cwd)

    def test_strings_only_reach_functions_that_take_text(self):
        self.assertEqual(run('len("abc")', quiet=True)[1], '3')
        self.assertEqual(run('from_base("ff", 16)', quiet=True)[1], '255')


class LimitTests(unittest.TestCase):
    def rejected(self, line, pattern):
        ok, _, err = run(line)
        self.assertFalse(ok)
        self.assertRegex(err, pattern)

    def test_size_limits(self):
        self.rejected('10^10^10', 'digits')
        self.rejected('2^2^2^2^2^2', r'more than 10\^30 digits')
        self.rejected('factorial(10^6)', 'at most')
        self.rejected('eye(1000)', 'at most')
        self.rejected('x' * (calc.MAX_INPUT_CHARS + 1), 'longer than')
        self.rejected('(' * 1000 + '1' + ')' * 1000, 'nested too deeply')
        self.assertEqual(run('(' * 50 + '1' + ')' * 50, quiet=True)[1], '1')
        # Python versions differ in where the parser gives up.
        self.rejected('-' * 3000 + '1', 'nested too deeply|too complex')

    def test_approximations_have_no_size_limit(self):
        ok, out, err = run('approx(2)^1e9', quiet=True)
        self.assertTrue(ok, err)
        self.assertTrue(out.startswith('4.61297600116907e+301029995'), out)

    def test_timeout_stops_a_long_computation(self):
        start = time.monotonic()
        ok, _, err = run('factorint(2^255 - 19 + 2^200)', timeout=1)
        self.assertLess(time.monotonic() - start, 15)
        self.assertFalse(ok)
        self.assertIn('timed out', err)


class CliTests(unittest.TestCase):
    def test_expression_from_arguments(self):
        r = cli('5', '+', '5')
        self.assertEqual((r.returncode, r.stdout, r.stderr), (0, '5 + 5 = 10\n', ''))
        r = cli('5+5')
        self.assertEqual(r.stdout, '5+5=10\n')

    def test_leading_minus_is_part_of_the_expression(self):
        self.assertEqual(cli('-5', '+', '3').stdout, '-5 + 3 = -2\n')
        self.assertEqual(cli('--', '-5', '+', '3').stdout, '-5 + 3 = -2\n')

    def test_quiet_option(self):
        self.assertEqual(cli('-q', '2^10').stdout, '1024\n')

    def test_errors_and_exit_codes(self):
        r = cli('1/0')
        self.assertEqual(r.returncode, 1)
        self.assertEqual(r.stdout, '')
        self.assertTrue(r.stderr.startswith('calc: '))
        self.assertEqual(cli('--bogus', '1').returncode, 2)
        self.assertEqual(cli('-p', '5000', 'pi').returncode, 2)
        self.assertEqual(cli('-t', '-1', '1').returncode, 2)

    def test_version_and_list(self):
        r = cli('-V')
        self.assertEqual(r.stdout, f'calc {calc.__version__}\n')
        r = cli('--list', 'prime')
        self.assertEqual(r.returncode, 0)
        self.assertIn('isprime(n)', r.stdout)
        self.assertEqual(cli('--list', 'zzzqqq').returncode, 1)

    def test_lines_from_stdin(self):
        r = cli(stdin='1+1\na := 3\nbad(\na^2\n')
        self.assertEqual(r.returncode, 1)
        self.assertEqual(r.stdout, '1+1=2\na := 3\na^2=9\n')
        self.assertIn('missing closing bracket', r.stderr)
        r = cli('-q', stdin='2*3\n')
        self.assertEqual((r.returncode, r.stdout), (0, '6\n'))

    def test_ascii_terminal(self):
        r = cli('1/3', encoding='ascii')
        self.assertEqual((r.returncode, r.stdout), (0, '1/3~0.333333333333333\n'))


if __name__ == '__main__':
    unittest.main()
