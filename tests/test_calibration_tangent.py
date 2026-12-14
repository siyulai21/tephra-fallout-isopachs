"""The manufactured alternate-proof controls use no fitted or published cases."""

from fractions import Fraction as Q
from tempfile import TemporaryDirectory
from pathlib import Path
import unittest

from benchmarks.wrapped_angular import calibration_tangent as exact
from benchmarks.wrapped_angular import calibration_tangent_report as study


def toy(incompatible=False):
    bounds = ((Q(1), Q(1)), (Q(2), Q(2))) if incompatible else ((Q(".9"), Q("1.1")),)*2
    return exact.Problem((Q(1), Q(2)), bounds, Q(0), Q(1, 3))


def well():
    # (exp(-x)-.5)^2 + .00001 is strictly positive on [0,2].
    return exact.Slack(0, ((Q(2), Q(1)), (Q(1), Q(-1)), (Q(0), Q(".25001"))))


class AlternateArithmetic(unittest.TestCase):

    def assertInside(self, pair, first, last):
        self.assertLess(Q(first), pair[0])
        self.assertLessEqual(*pair)
        self.assertLess(pair[1], Q(last))

    def test_machin_and_decreasing_exponential(self):
        self.assertInside(exact.PI, "3.14159265358979323846", "3.14159265358979323847")
        self.assertInside(exact.damp(Q(1)), ".36787944117144232159", ".36787944117144232160")
        self.assertInside(exact.damp(Q(".5")), ".60653065971263342360", ".60653065971263342361")
        self.assertEqual(exact.damp(Q(0)), (Q(1), Q(1)))
        self.assertEqual(exact.damp(Q(5000)), (Q(0), Q(1, exact.UNIT)))
        tiny = Q(1, 10**30)
        self.assertInside(exact.damp(tiny), 1-tiny, 1-tiny+tiny**2/2)
        with self.assertRaises(ArithmeticError):
            exact.damp(Q(-1))

    def test_kernel_density_and_derivative_at_positive_rate_and_zero(self):
        D = exact.DISK
        uniform, derivative = exact.volume(Q(0))
        self.assertEqual(uniform, tuple(v*D**2/100000 for v in exact.PI))
        self.assertEqual(derivative, tuple(v*D**3/150000 for v in exact.PI))
        value, slope = exact.volume(1/D)
        # With beta D = 1, the two normalized integrals are 1-2/e and 2-5/e.
        first = (value[0]/(exact.C[1]*D**2), value[1]/(exact.C[0]*D**2))
        second = (slope[0]/(exact.C[1]*D**3), slope[1]/(exact.C[0]*D**3))
        self.assertInside(first, ".26424111765711535", ".26424111765711536")
        self.assertInside(second, ".16060279414278839", ".16060279414278840")
        tiny = Q(1, 10**15)
        value, slope = exact.volume(tiny)
        self.assertInside(value, uniform[0]-tiny*derivative[1], uniform[1])
        self.assertInside(slope, derivative[0]-tiny*exact.C[1]*D**4/4, derivative[1])

    def test_decimal_strings_only_and_primal(self):
        for malformed in [True, 4., " 1", ".5", "1/0", "nan"]:
            with self.assertRaises(ArithmeticError):
                exact.read_number(malformed)
        self.assertEqual(exact.read_number("1.5e-2"), Q(3, 200))
        self.assertEqual(exact.read_number("1/300"), Q(1, 300))
        self.assertEqual(exact.feasible(toy(), [("0", "1")]), exact.volume(Q(0))[0])
        exact.feasible(toy(), [("0", "0.99"), ("1/3", "0.02")])
        for atoms in [[("0", "-1")], [("1/2", "1")], [("0", "1.11")], []]:
            with self.assertRaises(ArithmeticError):
                exact.feasible(toy(), atoms)

    def test_dual_signs_and_tangent_vs_chord(self):
        data = toy()
        low, lower = exact.certificate(data, "minimum", ["0.00001", "0"])
        high, upper = exact.certificate(data, "maximum", ["10000", "-1"])
        self.assertEqual(low, Q("0.000009"))
        self.assertEqual(high, Q("10999.1"))
        for slack in (lower, upper):
            self.assertEqual(exact.prove(data, slack)["status"], "verified")
            x, y = slack.lower_chord(data.start, data.end)
            for i in range(11):
                t = Q(i, 10)
                self.assertLessEqual((1-t)*x+t*y, slack.upper_at(data.end*t))
        neg = exact.Slack(0, ((Q(1), Q(-1)),))
        self.assertEqual(neg.lower_chord(Q(0), Q(1)), (-1, -exact.damp(Q(1))[1]))
        pos = exact.Slack(0, ((Q(1), Q(1)),))
        self.assertEqual(pos.lower_chord(Q(0), Q(4))[1], -exact.damp(Q(2))[1])

    def test_subdivision_counterexample_and_budget(self):
        data = exact.Problem((Q(1),), ((Q(1), Q(1)),), Q(0), Q(2))
        valid = well()
        result = exact.prove(data, valid)
        self.assertEqual(result["status"], "verified")
        self.assertGreater(result["leaves"], 1)
        self.assertEqual(result["segments"], 2*result["leaves"]-1)
        self.assertEqual(exact.prove(data, valid, cap=1)["status"], "budget")
        self.assertEqual(exact.prove(data, valid, limit=0)["status"], "depth")
        failure = exact.Slack(0, (*valid.terms[:-1], (Q(0), Q(".2499"))))
        self.assertGreater(failure.upper_at(Q(0)), 0)
        self.assertGreater(failure.upper_at(Q(2)), 0)
        status = exact.prove(data, failure)
        self.assertEqual(status["status"], "negative")
        self.assertLess(failure.upper_at(Q(status["point"])), 0)

    def test_original_endpoints_and_exclusions_require_signed_proof(self):
        values = dict(status="excluded", true_total="unavailable", separating_margin="1")
        trial = dict(status="excluded", history=[dict(kind="exclude", status=0,
                                                     proposal=dict(coefficients=["-1", "1"]))])
        example = study.candidate("unit", toy(True), values, [trial])
        self.assertEqual(example["summary"]["audit"], "confirmed")
        changed = study.candidate("unit", toy(True), dict(values, separating_margin="2"), [trial])
        self.assertEqual(changed["summary"]["audit"], "withheld")
        self.assertEqual(study.candidate("unit", toy(), values, [trial])["summary"]["audit"], "withheld")
        with TemporaryDirectory() as temporary:
            path = Path(temporary)/"test.json"
            job = ("unit", toy(True), values, [trial])
            self.assertEqual(study.completed(path, {"p": 1}, job), example)
            self.assertEqual(study.completed(path, {"p": 1}, job), example)
            with self.assertRaises(ArithmeticError):
                study.completed(path, {"p": 2}, job)

    def test_uncovered_interval_and_ratio(self):
        cover = exact.Cover(Q(0))
        cover.add(Q(0), Q(1, 4), Q(0))
        for wrong in (Q(0), Q(1, 2)):
            with self.assertRaises(ArithmeticError):
                cover.add(wrong, Q(1), Q(0))
        row = dict(min_dual="3", min_example="4", max_example="8", max_dual="9",
                   ratio_lower="2", ratio_upper="3", true_km3="7", true_total="attainable")
        study.ratio_and_total(row)
        study.ratio_and_total(dict(row, true_total="above", true_km3="10"))
        with self.assertRaises(ArithmeticError):
            study.ratio_and_total(dict(row, ratio_upper="2.99"))
        with self.assertRaises(ArithmeticError):
            study.ratio_and_total(dict(row, true_total="below"))
