"""Exact run probabilities for stationary binary sequences.

The finite-horizon public functions return fractions when their input is rational.
Decimal inputs are interpreted as written (for example, 0.05 means 1/20).
"""

from fractions import Fraction
from functools import lru_cache
from itertools import accumulate
from math import comb, lcm


def rational(value):
    return value if isinstance(value, Fraction) else Fraction(str(value))


def _parameters(p, rho, *, exchangeable=False):
    p, rho = rational(p), rational(rho)
    if not 0 <= p <= 1:
        raise ValueError("p must be in [0, 1]")
    if exchangeable and not 0 <= rho <= 1:
        raise ValueError("Beta-Bernoulli requires rho in [0, 1]")
    if not exchangeable:
        a, b = p * (1 - rho), (1 - p) * (1 - rho)
        if not (0 <= a <= 1 and 0 <= b <= 1):
            raise ValueError("Markov transition probabilities must be in [0, 1]")
    return p, rho


def markov_parameters(p, rho):
    """Return (a, b, c) where a=P(1|0), b=P(0|1), c=P(1|1)."""
    p, rho = _parameters(p, rho)
    return p * (1 - rho), (1 - p) * (1 - rho), p + rho * (1 - p)


def beta_parameters(p, rho):
    """Return the positive beta shape parameters for an interior pair."""
    p, rho = _parameters(p, rho, exchangeable=True)
    if not (0 < p < 1 and 0 < rho < 1):
        raise ValueError("positive beta shape parameters require interior p and rho")
    concentration = (1 - rho) / rho
    return p * concentration, (1 - p) * concentration


def _validate_sizes(N, r):
    if not isinstance(N, int) or not isinstance(r, int) or N < 0 or r < 1:
        raise ValueError("require integer N >= 0 and r >= 1")


def _requested_horizons(N, horizons):
    requested = set(range(N + 1) if horizons is None else horizons)
    if any(not isinstance(n, int) or not 0 <= n <= N for n in requested):
        raise ValueError("requested horizons must be integers from 0 through N")
    return requested


def block_probability(model, p, rho, r):
    """Probability that a specified block of r observations consists of ones."""
    _validate_sizes(0, r)
    if model == "iid":
        p, _ = _parameters(p, 0)
        return p**r
    if model == "markov":
        p, rho = _parameters(p, rho)
        return p * markov_parameters(p, rho)[2] ** (r - 1)
    if model == "beta":
        p, rho = _parameters(p, rho, exchangeable=True)
        result = p
        for j in range(1, r):
            result *= (p * (1 - rho) + j * rho) / (1 + (j - 1) * rho)
        return result
    raise ValueError(f"unknown model: {model}")


def _markov_integer_parameters(p, rho):
    p, rho = _parameters(p, rho)
    a, b, c = markov_parameters(p, rho)
    scale = lcm(p.denominator, a.denominator, b.denominator, c.denominator)
    return scale, int(p * scale), int(a * scale), int(b * scale), int(c * scale)


def markov_hits(N, r, p, rho, horizons=None):
    """Absorbing suffix-length DP, returning requested horizons through N.

    All masses after n trials have the shared denominator scale**n.
    Set rho=0 for the IID model.
    """
    _validate_sizes(N, r)
    scale, first, a, b, c = _markov_integer_parameters(p, rho)
    requested = _requested_horizons(N, horizons)
    answers = {n: Fraction(0) for n in requested if n < r}
    if N < r:
        return answers
    alive = [scale - first] + [0] * (r - 1)
    hit = first if r == 1 else 0
    if r > 1:
        alive[1] = first
    denominator = scale
    if 1 in requested and r == 1:
        answers[1] = Fraction(hit, denominator)
    for n in range(2, N + 1):
        hit *= scale
        zero = alive[0]
        new_zero = (scale - a) * zero + b * sum(alive[1:])
        if r == 1:
            hit += a * zero
            alive[0] = new_zero
        else:
            hit += c * alive[-1]
            alive = [new_zero, a * zero] + [c * mass for mass in alive[1:-1]]
        denominator *= scale
        if n in requested and n >= r:
            answers[n] = Fraction(hit, denominator)
    return answers


def markov_hits_collapsed(N, r, p, rho, horizons):
    """Independent exact first-hit recurrence used for full-support tables."""
    _validate_sizes(N, r)
    horizons = _requested_horizons(N, horizons)
    scale, first, a, b, c = _markov_integer_parameters(p, rho)
    answers = {n: Fraction(0) for n in horizons if n < r}
    if N < r:
        return answers
    # zero[m] counts surviving paths whose most recent observation was zero.
    zero = [0, scale - first]
    survived = scale - (first if r == 1 else 0)
    normalizer = scale
    repeat = c ** (r - 1)
    if 1 in horizons and r == 1:
        answers[1] = Fraction(first, scale)
    for n in range(2, N + 1):
        normalizer *= scale
        zero.append((scale - a) * zero[-1] + b * (survived - zero[-1]))
        survived *= scale
        if n == r:
            survived -= first * repeat
        elif n > r:
            survived -= zero[n - r] * a * repeat
        if n in horizons and n >= r:
            answers[n] = Fraction(normalizer - survived, normalizer)
    return answers


@lru_cache(maxsize=500)
def event_coefficients(r, horizons):
    """Counts of length-n binary paths with k ones and a run of length >=r.

    A safe prefix can be followed by either symbol, except when the first
    forbidden run ends precisely on the new symbol.
    """
    if not horizons:
        return {}
    N = max(horizons)
    _validate_sizes(N, r)
    rows = {n: (0,) * (n + 1) for n in horizons if n < r}
    if N < r:
        return rows
    safe = [_all_word_counts(n) for n in range(r)]
    for n in range(r, N + 1):
        previous = safe[-1]
        current = [left + right for left, right in
                   zip(previous + (0,), (0,) + previous)]
        if n == r:
            current[r] -= 1
        else:
            for k, disallowed in enumerate(safe[n - r - 1], start=r):
                current[k] -= disallowed
        safe.append(tuple(current))
        if n in horizons:
            rows[n] = tuple(total - count for total, count in zip(_all_word_counts(n), current))
    return rows


@lru_cache(maxsize=500)
def _all_word_counts(n):
    return tuple(comb(n, k) for k in range(n + 1))


@lru_cache(maxsize=600)
def _beta_path_weights(n, p, rho):
    """Shared numerator array and denominator for beta-integrated paths."""
    alpha, beta = beta_parameters(p, rho)
    scale = lcm(alpha.denominator, beta.denominator)
    A, B = int(alpha * scale), int(beta * scale)
    left = tuple(accumulate((A + j * scale for j in range(n)), int.__mul__, initial=1))
    right = tuple(accumulate((B + j * scale for j in range(n)), int.__mul__, initial=1))
    denominator = 1
    for j in range(n):
        denominator *= A + B + j * scale
    return tuple(x * y for x, y in zip(left, reversed(right))), denominator


def integrate_coefficients(coefficients, p, rho, r):
    """Integrate a run-event polynomial in the unnormalized Bernstein basis."""
    p, rho = _parameters(p, rho, exchangeable=True)
    n = len(coefficients) - 1
    if n < r or p == 0:
        return Fraction(0)
    if p == 1 or rho == 1:
        return p
    if rho == 0:
        return markov_hits(n, r, p, 0, (n,))[n]
    weights, denominator = _beta_path_weights(n, p, rho)
    numerator = sum(count * weight for count, weight
                    in zip(coefficients[r:], weights[r:]))
    return Fraction(numerator, denominator)


def beta_hits(N, r, p, rho, horizons=None):
    """Exact beta mixture of the conditional IID run-event polynomial."""
    _validate_sizes(N, r)
    p, rho = _parameters(p, rho, exchangeable=True)
    selected = tuple(sorted(_requested_horizons(N, horizons)))
    if not selected:
        return {}
    if p in (0, 1) or rho == 1:
        return {n: p if n >= r else Fraction(0) for n in selected}
    if rho == 0:
        return markov_hits(N, r, p, 0, selected)
    return {n: integrate_coefficients(row, p, rho, r)
            for n, row in event_coefficients(r, selected).items()}


def beta_predictive_hits(N, r, p, rho, *, exact=False):
    """Independent DP in (ones so far, suffix length) using beta prediction."""
    _validate_sizes(N, r)
    p, rho = _parameters(p, rho, exchangeable=True)
    if not (0 < p < 1 and 0 < rho < 1):
        f = beta_hits(N, r, p, rho)
        return f if exact else {n: float(value) for n, value in f.items()}
    alpha, beta = beta_parameters(p, rho)
    if exact:
        alive = {(0, 0): Fraction(1)}
        hit = Fraction(0)
        out = {0: hit}
        for n in range(N):
            future = {}
            for (k, j), mass in alive.items():
                q = (alpha + k) / (alpha + beta + n)
                future[k, 0] = future.get((k, 0), 0) + (1 - q) * mass
                if j + 1 == r:
                    hit += q * mass
                else:
                    future[k + 1, j + 1] = future.get((k + 1, j + 1), 0) + q * mass
            alive = future
            out[n + 1] = hit
        return out
    import numpy as np

    alpha, beta = float(alpha), float(beta)
    alive = np.zeros((N + 1, r))
    alive[0, 0] = 1.0
    out = {0: 0.0}
    hit = 0.0
    for n in range(N):
        q = (alpha + np.arange(n + 1)) / (alpha + beta + n)
        zero = (1 - q) * alive[: n + 1, :].sum(axis=1)
        one = q[:, None] * alive[: n + 1, :]
        hit += float(one[:, -1].sum())
        alive[1 : n + 2, 1:] = one[:, :-1]
        alive[: n + 1, 0] = zero
        out[n + 1] = hit
    return out


def conditional_iid_hits(N, r, theta, horizons):
    """Vectorized positive-mass IID DP for the conditional quadrature."""
    import numpy as np

    _validate_sizes(N, r)
    horizons = _requested_horizons(N, horizons)
    theta = np.asarray(theta, dtype=float)
    alive = np.zeros((r, theta.size))
    alive[0, :] = 1.0
    hit = np.zeros(theta.size)
    out = {0: hit.copy()} if 0 in horizons else {}
    for n in range(1, N + 1):
        zero = (1 - theta) * alive.sum(axis=0)
        hit += theta * alive[-1]
        alive[1:] = theta * alive[:-1]
        alive[0] = zero
        if n in horizons:
            out[n] = hit.copy()
    return out


def beta_quadrature_hits(N, r, p, rho, horizons):
    """Gauss-Jacobi, exact for the polynomial in exact arithmetic."""
    from scipy.special import roots_jacobi

    _validate_sizes(N, r)
    p, rho = _parameters(p, rho, exchangeable=True)
    if not (0 < p < 1 and 0 < rho < 1):
        return {n: float(value) for n, value in beta_hits(N, r, p, rho, horizons).items()}
    alpha, beta = beta_parameters(p, rho)
    count = (N + 2) // 2
    nodes, weights = roots_jacobi(count, float(beta - 1), float(alpha - 1))
    weights /= weights.sum()
    conditional = conditional_iid_hits(N, r, (nodes + 1) / 2, horizons)
    return {n: float(weights @ value) for n, value in conditional.items()}


def hit_probability(model, N, r, p, rho=0):
    """P(longest run among the N observations >= r), with a fresh window."""
    if model == "iid":
        return markov_hits(N, r, p, 0, (N,))[N]
    if model == "markov":
        return markov_hits(N, r, p, rho, (N,))[N]
    if model == "beta":
        return beta_hits(N, r, p, rho, (N,))[N]
    raise ValueError(f"unknown model: {model}")
