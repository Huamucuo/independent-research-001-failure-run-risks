"""Symbolic checks and independent exact/numerical verification."""

import itertools
import math
import unittest
from fractions import Fraction as F

import sympy as sp

from runrisk import (
    beta_hits, beta_parameters, beta_predictive_hits, beta_quadrature_hits,
    block_probability, event_coefficients, hit_probability, markov_hits,
    markov_hits_collapsed, markov_parameters,
)

P_GRID = tuple(map(F, ("0.01", "0.02", "0.05", "0.10", "0.20")))
RHO_GRID = tuple(map(F, ("0", "0.05", "0.10", "0.20", "0.40", "0.60")))
N_GRID = (20, 50, 100, 200)
R_GRID = (2, 3, 4, 5)
MODELS = ("iid", "markov", "beta")
THRESHOLDS = tuple(map(F, ("0.01", "0.05", "0.10")))


def symbolic_checks():
    p, rho, j = sp.symbols("p rho j", positive=True)
    alpha, beta = sp.symbols("alpha beta", positive=True)
    c = p + rho * (1 - p)
    q = (p * (1 - rho) + j * rho) / (1 + (j - 1) * rho)
    f = q / c
    a = p * (1 - rho)
    b = (1 - p) * (1 - rho)
    P = sp.Matrix([[1 - a, a], [b, c]])
    pi = sp.Matrix([[1 - p, p]])
    centered = sp.Matrix([-p, 1 - p])
    total = alpha + beta
    mean = alpha / total
    second = alpha * (alpha + 1) / (total * (total + 1))
    r3_difference = (p * c * q - p * c**2).subs(j, 2)
    checks = {
        "Markov stationarity": all(sp.simplify(x) == 0 for x in pi * P - pi),
        "Markov centered eigenvector": all(sp.simplify(x) == 0
                                           for x in P * centered - rho * centered),
        "Beta correlation": sp.simplify(
            (second - mean**2) / (mean * (1 - mean)) - 1 / (total + 1)) == 0,
        "j=1 equality": sp.simplify((q - c).subs(j, 1)) == 0,
        "increment over Markov": sp.factor(
            q - c - (j - 1) * rho * (1 - c) / (1 + (j - 1) * rho)) == 0,
        "r=3 gap": sp.factor(r3_difference - p * c * rho * (1 - c) / (1 + rho)) == 0,
        "ratio derivative w.r.t. p": sp.factor(
            sp.diff(f, p)
            + (j - 1) * rho * (1 - rho) / ((1 + (j - 1) * rho) * c**2)) == 0,
        "ratio derivative w.r.t. rho": sp.factor(
            sp.diff(f, rho) - (j - 1) * (1 - p) * (p * (1 - rho)**2 - j * rho**2)
            / ((1 + (j - 1) * rho)**2 * c**2)) == 0,
    }
    return {name: bool(passed) for name, passed in checks.items()}


def cross_validate_grid():
    """Use two Beta checks and two independent scalar Markov/IID recurrences."""
    errors = {"jacobi_absolute": 0.0, "predictive_absolute": 0.0}
    by_model = {model: 0 for model in MODELS}
    for p, rho, r in itertools.product(P_GRID, RHO_GRID, R_GRID):
        markov = markov_hits(200, r, p, rho, N_GRID)
        iid = markov_hits(200, r, p, 0, N_GRID)
        beta = beta_hits(200, r, p, rho, N_GRID)
        if markov != markov_hits_collapsed(200, r, p, rho, N_GRID):
            raise AssertionError((p, rho, r, "Markov recurrence mismatch"))
        if iid != markov_hits_collapsed(200, r, p, 0, N_GRID):
            raise AssertionError((p, rho, r, "IID recurrence mismatch"))
        jacobi = beta_quadrature_hits(200, r, p, rho, N_GRID)
        predictive = beta_predictive_hits(200, r, p, rho)
        for n in N_GRID:
            for source, approx in (("jacobi", jacobi), ("predictive", predictive)):
                error_key = f"{source}_absolute"
                errors[error_key] = max(errors[error_key], abs(float(beta[n]) - approx[n]))
            for model, results in (("iid", iid), ("markov", markov), ("beta", beta)):
                block = block_probability(model, p, rho, r)
                assert block <= results[n] <= min(F(1), (n - r + 1) * block)
                by_model[model] += 1
        for estimates in (iid, markov, beta):
            values = [estimates[n] for n in N_GRID]
            assert values == sorted(values)
        if rho == 0:
            assert iid == markov == beta
    return {"comparisons_per_model": by_model, **errors,
            "jacobi_tolerance": 5e-9, "predictive_tolerance": 5e-13}


def longest(bits):
    return max((sum(1 for _ in group) for symbol, group in itertools.groupby(bits)
                if symbol == 1), default=0)


def exact_word_probability(bits, model, p, rho):
    """Direct mass for a whole word, independent of the production DP."""
    if not bits:
        return F(1)
    n, k = len(bits), sum(bits)
    if model == "iid" or rho == 0:
        return p**k * (1 - p)**(n - k)
    if model == "markov":
        transition = {(0, 0): 1 - p * (1 - rho),
                      (0, 1): p * (1 - rho),
                      (1, 0): (1 - p) * (1 - rho),
                      (1, 1): 1 - (1 - p) * (1 - rho)}
        initial = p if bits[0] else 1 - p
        return initial * math.prod(transition[pair] for pair in zip(bits, bits[1:]))
    if rho == 1 or p in (0, 1):
        return p if k == n else 1 - p if k == 0 else F(0)
    alpha, beta = p * (1 - rho) / rho, (1 - p) * (1 - rho) / rho
    numerator = math.prod(alpha + h for h in range(k)) * math.prod(
        beta + h for h in range(n - k))
    return numerator / math.prod(alpha + beta + h for h in range(n))


class RunRiskTests(unittest.TestCase):
    def test_symbolic(self):
        for identity, passed in symbolic_checks().items():
            self.assertTrue(passed, identity)

    def test_fixed_block_grid_and_example(self):
        for p, rho in itertools.product(P_GRID, RHO_GRID):
            a, b, c = markov_parameters(p, rho)
            self.assertTrue(0 <= a <= 1 and 0 <= b <= 1 and 0 <= c <= 1)
            if rho:
                alpha, beta = beta_parameters(p, rho)
                self.assertGreater(min(alpha, beta), 0)
            for r in range(1, 9):
                mp = block_probability("markov", p, rho, r)
                bp = block_probability("beta", p, rho, r)
                self.assertEqual(hit_probability("markov", r, r, p, rho), mp)
                self.assertEqual(hit_probability("beta", r, r, p, rho), bp)
                if rho and r >= 3:
                    self.assertGreater(bp, mp)
                else:
                    self.assertEqual(bp, mp)
        p, rho = F(1, 20), F(1, 5)
        self.assertEqual(block_probability("iid", p, rho, 3), F(1, 8000))
        self.assertEqual(block_probability("markov", p, rho, 3), F(9, 3125))
        self.assertEqual(block_probability("beta", p, rho, 3), F(11, 2500))
        for model in MODELS:
            for r in R_GRID:
                self.assertEqual(hit_probability(model, r + 1, r, p, rho),
                                 2 * block_probability(model, p, rho, r)
                                 - block_probability(model, p, rho, r + 1))
        self.assertGreater(hit_probability("beta", 10, 3, p, rho),
                           hit_probability("markov", 10, 3, p, rho))
        self.assertLess(hit_probability("beta", 20, 3, p, rho),
                        hit_probability("markov", 20, 3, p, rho))

    def test_exhaustive_words(self):
        scenarios = (("0.05", "0.20"), ("0.01", "0.60"), ("0.5", "0.4"),
                     ("0.20", "0"), ("0.8", "1"), ("0", "0.2"), ("1", "0.2"))
        tasks = [(model, F(p), F(rho))
                 for (p, rho), model in itertools.product(scenarios, MODELS)]
        tasks.append(("markov", F(1, 2), F(-1)))
        for n in range(9):
            words = [(word, longest(word)) for word in itertools.product((0, 1), repeat=n)]
            for model, p, rho in tasks:
                masses = [F(0)] * (n + 1)
                for word, k in words:
                    masses[k] += exact_word_probability(word, model, p, rho)
                self.assertEqual(sum(masses), 1)
                for r in range(1, n + 3):
                    self.assertEqual(hit_probability(model, n, r, p, rho), sum(masses[r:]),
                                     (model, p, rho, n, r))

    def test_polynomial_coefficients(self):
        for n in range(9):
            for r in range(1, n + 3):
                counts = [0] * (n + 1)
                for word in itertools.product((0, 1), repeat=n):
                    if longest(word) >= r:
                        counts[sum(word)] += 1
                self.assertEqual(event_coefficients(r, (n,))[n], tuple(counts))

    def test_exact_predictive_dp(self):
        for p, rho in ((F(1, 100), F(3, 5)), (F(1, 20), F(1, 5)), (F(1, 5), F(1, 20))):
            for r in range(1, 7):
                self.assertEqual(beta_hits(10, r, p, rho),
                                 beta_predictive_hits(10, r, p, rho, exact=True))

    def test_gap_compositions(self):
        for r in R_GRID:
            for n, counts in event_coefficients(r, N_GRID).items():
                for k, hit in enumerate(counts):
                    m = n - k
                    safe = sum((-1)**j * math.comb(m + 1, j) * math.comb(n - r * j, m)
                               for j in range(min(m + 1, k // r) + 1))
                    self.assertEqual(hit, math.comb(n, k) - safe)

    def test_boundaries(self):
        for model in MODELS:
            self.assertEqual(hit_probability(model, 0, 1, "0.05", 0), 0)
            self.assertEqual(hit_probability(model, 2, 3, "0.05", 0), 0)
            self.assertEqual(hit_probability(model, 20, 3, 0, "0.20"), 0)
            self.assertEqual(hit_probability(model, 20, 3, 1, "0.20"), 1)
            with self.assertRaises(ValueError):
                hit_probability(model, 2, 0, "0.05", 0)
        for model in ("markov", "beta"):
            self.assertEqual(hit_probability(model, 20, 3, "0.05", 1), F(1, 20))
            with self.assertRaises(ValueError):
                hit_probability(model, 20, 3, "0.05", "1.5")
        with self.assertRaises(ValueError):
            hit_probability("beta", 10, 2, "0.5", "-0.2")
        with self.assertRaises(ValueError):
            hit_probability("markov", 10, 2, "0.01", "-0.2")
        self.assertEqual(hit_probability("markov", 10, 2, "0.5", -1), 0)
        self.assertEqual(hit_probability("markov", 2, 1, "0.5", -1), 1)
        self.assertEqual(hit_probability("iid", 4, 1, "0.1"), 1 - F(9, 10)**4)

    def test_full_grid_cross_verification(self):
        checks = cross_validate_grid()
        for method in ("jacobi", "predictive"):
            self.assertLessEqual(checks[f"{method}_absolute"], checks[f"{method}_tolerance"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
