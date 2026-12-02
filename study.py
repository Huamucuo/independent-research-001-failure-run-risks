"""Generate exact tables, independent stochastic verification and figures."""

import argparse
import csv
from decimal import Decimal, localcontext
from fractions import Fraction as F
import itertools
import json
from pathlib import Path
import platform
import unittest

import matplotlib
import numpy as np
import scipy
from scipy.stats import binomtest
import sympy

from check_models import (
    MODELS, N_GRID, P_GRID, R_GRID, RHO_GRID, THRESHOLDS,
    RunRiskTests, cross_validate_grid, symbolic_checks,
)
from runrisk import (
    beta_hits, beta_parameters, block_probability, event_coefficients,
    hit_probability, integrate_coefficients, markov_hits, markov_hits_collapsed,
    markov_parameters,
)

SEED = 20261201
REPLICATES = 200_000
CURVE_CASES = ((F("0.05"), F("0.20"), 3), (F("0.01"), F("0.05"), 5),
               (F("0.05"), F("0.20"), 5), (F("0.20"), F("0.60"), 2))
SIMULATION_CASES = (("0.05", "0.20", 3, 3), ("0.05", "0.20", 20, 3),
                    ("0.05", "0.20", 100, 3), ("0.01", "0.10", 50, 5),
                    ("0.20", "0.60", 200, 2))


def decimal(value):
    if isinstance(value, F):
        with localcontext() as context:
            context.prec = 19
            return str(Decimal(value.numerator) / Decimal(value.denominator))
    return value


def json_value(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, F):
        return decimal(value)
    raise TypeError(f"Unsupported value in study summary: {type(value).__name__}")


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows({key: decimal(item) for key, item in row.items()} for row in rows)


def fixed_grid():
    return [{
        "p": p, "rho": rho, "r": r, **probabilities,
        "beta_minus_markov": probabilities["beta"] - probabilities["markov"],
        "beta_over_markov": probabilities["beta"] / probabilities["markov"],
        "iid_fraction": str(probabilities["iid"]),
        "markov_fraction": str(probabilities["markov"]),
        "beta_fraction": str(probabilities["beta"]),
    } for p, rho, r in itertools.product(P_GRID, RHO_GRID, R_GRID)
        for probabilities in ({m: block_probability(m, p, rho, r) for m in MODELS},)]


def hit_grid():
    rows = []
    for p, rho, r in itertools.product(P_GRID, RHO_GRID, R_GRID):
        iid = markov_hits(max(N_GRID), r, p, 0, N_GRID)
        markov = markov_hits(max(N_GRID), r, p, rho, N_GRID)
        beta = beta_hits(max(N_GRID), r, p, rho, N_GRID)
        for n in N_GRID:
            rows.append({
                "p": p, "rho": rho, "N": n, "r": r,
                "iid": iid[n], "markov": markov[n], "beta": beta[n],
                "beta_minus_markov": beta[n] - markov[n],
                "beta_over_markov": beta[n] / markov[n],
                "markov_minus_iid": markov[n] - iid[n],
                "beta_minus_iid": beta[n] - iid[n],
                "iid_fraction": str(iid[n]), "markov_fraction": str(markov[n]),
                "beta_fraction": str(beta[n]),
            })
    return rows


def horizon_curves():
    rows = []
    for p, rho, r in CURVE_CASES:
        iid = markov_hits(200, r, p, 0)
        markov = markov_hits(200, r, p, rho)
        beta = beta_hits(200, r, p, rho)
        for n in range(201):
            rows.append({"p": p, "rho": rho, "N": n, "r": r,
                         "iid": iid[n], "markov": markov[n], "beta": beta[n],
                         "beta_minus_markov": beta[n] - markov[n]})
    return rows


def maximum_distributions(hits):
    """Full support, with probabilities differenced and checked as fractions."""
    out = []
    expected = {(row["p"], row["rho"], row["N"], row["r"]): row for row in hits}
    for p, rho in itertools.product(P_GRID, RHO_GRID):
        tails = {m: {n: [F(1)] for n in N_GRID} for m in MODELS}
        for r in range(1, max(N_GRID) + 1):
            horizons = tuple(n for n in N_GRID if n >= r)
            iid = markov_hits_collapsed(max(horizons), r, p, 0, horizons)
            markov = iid if rho == 0 else markov_hits_collapsed(
                max(horizons), r, p, rho, horizons)
            if rho:
                beta = {n: integrate_coefficients(counts, p, rho, r)
                        for n, counts in event_coefficients(r, horizons).items()}
            else:
                beta = iid
            for n in horizons:
                for model, estimates in (("iid", iid), ("markov", markov), ("beta", beta)):
                    tails[model][n].append(estimates[n])
                    if r in R_GRID:
                        assert estimates[n] == expected[p, rho, n, r][model]
        for n in N_GRID:
            columns = {}
            for model in MODELS:
                tail = tails[model][n] + [F(0)]
                masses = [above - strictly_above for above, strictly_above
                          in zip(tail, tail[1:])]
                assert len(masses) == n + 1 and min(masses) >= 0 and sum(masses) == 1
                columns[model] = (tail, masses)
            for k in range(n + 1):
                record = {"p": p, "rho": rho, "N": n, "k": k}
                for model, (tail, masses) in columns.items():
                    record[f"{model}_pmf"] = masses[k]
                    record[f"{model}_ge_k"] = tail[k]
                    record[f"{model}_cdf"] = 1 - tail[k + 1]
                out.append(record)
    return out


def decisions(hits):
    rows = []
    for hit in hits:
        for threshold in THRESHOLDS:
            flags = {m: int(hit[m] >= threshold) for m in MODELS}
            beta_only = flags["beta"] > flags["markov"]
            markov_only = flags["markov"] > flags["beta"]
            label = ("beta_only" if beta_only else "markov_only" if markov_only
                     else "both_above" if flags["beta"] else "both_below")
            rows.append({
                **{key: hit[key] for key in ("p", "rho", "N", "r")},
                "threshold": threshold,
                **{m: hit[m] for m in MODELS},
                **{f"{m}_meets_threshold": flags[m] for m in MODELS},
                **{f"{m}_tier": sum(hit[m] >= t for t in THRESHOLDS) for m in MODELS},
                "beta_markov_decision": label,
                "iid_differs_from_markov": int(flags["iid"] != flags["markov"]),
                "iid_differs_from_beta": int(flags["iid"] != flags["beta"]),
                "regret_if_markov_true_beta_action_per_L":
                    abs(hit["markov"] - threshold) if beta_only or markov_only else F(0),
                "regret_if_beta_true_markov_action_per_L":
                    abs(hit["beta"] - threshold) if beta_only or markov_only else F(0),
            })
    return rows


def management_boundaries():
    """Bracket the strictly monotone root H(p)=threshold at each rho exactly."""
    n = 100
    out = []
    for r, tick, threshold in itertools.product((3, 5), range(61), THRESHOLDS):
        rho = F(tick, 100)
        item = {"N": n, "r": r, "rho": rho, "threshold": threshold}
        for model in ("markov", "beta"):
            low, high = F(0), F(1)
            for _ in range(26):
                mid = (low + high) / 2
                if hit_probability(model, n, r, mid, rho) >= threshold:
                    high = mid
                else:
                    low = mid
            assert hit_probability(model, n, r, low, rho) < threshold
            assert hit_probability(model, n, r, high, rho) >= threshold
            item[f"{model}_p_lower"] = low
            item[f"{model}_p_upper"] = high
            item[f"{model}_p_lower_fraction"] = str(low)
            item[f"{model}_p_upper_fraction"] = str(high)
        out.append(item)
    return out


def simulate_count(rng, model, p, rho, n, r):
    """Simulate raw binary sequences, without using a probability recurrence."""
    if model == "beta":
        alpha, beta = beta_parameters(p, rho)
        theta = rng.beta(float(alpha), float(beta), size=REPLICATES)
    else:
        theta = float(p)
    last = rng.random(REPLICATES) < theta
    suffix = last.astype(np.int16)
    present = suffix >= r
    if model == "markov":
        a, _, c = map(float, markov_parameters(p, rho))
    for _ in range(1, n):
        if model == "markov":
            theta = np.where(last, c, a)
        last = rng.random(REPLICATES) < theta
        suffix = (suffix + 1) * last
        present |= suffix >= r
    return int(np.count_nonzero(present))


def monte_carlo():
    rows = []
    tasks = list(itertools.product(SIMULATION_CASES, MODELS))
    generators = (np.random.Generator(np.random.PCG64(stream))
                  for stream in np.random.SeedSequence(SEED).spawn(len(tasks)))
    cutoff = 0.01 / len(tasks)
    for (scenario, model), rng in zip(tasks, generators):
        p, rho = map(F, scenario[:2])
        n, r = scenario[2:]
        target = float(hit_probability(model, n, r, p, rho))
        count = simulate_count(rng, model, p, rho, n, r)
        test = binomtest(count, REPLICATES, target)
        interval = test.proportion_ci(confidence_level=0.95, method="wilson")
        rows.append({
            "model": model, "p": p, "rho": rho, "N": n, "r": r,
            "seed": SEED, "trials": REPLICATES, "hits": count,
            "exact_target": target, "estimate": count / REPLICATES,
            "expected_hits": REPLICATES * target, "wilson95_lower": interval.low,
            "wilson95_upper": interval.high, "binomial_p": test.pvalue,
            "bonferroni_cutoff": cutoff, "passes": bool(test.pvalue >= cutoff),
        })
    assert all(row["passes"] for row in rows)
    return rows


def grid_order(rows):
    counts = {"beta_gt_markov": 0, "markov_gt_beta": 0, "tie": 0,
              "iid_lt_markov": 0, "iid_lt_beta": 0, "iid_gt_markov": 0, "iid_gt_beta": 0}
    for row in rows:
        b, m, i = row["beta"], row["markov"], row["iid"]
        key = "beta_gt_markov" if b > m else "markov_gt_beta" if m > b else "tie"
        counts[key] += 1
        for model, value in (("markov", m), ("beta", b)):
            counts[f"iid_lt_{model}"] += i < value
            counts[f"iid_gt_{model}"] += i > value
    return counts


def summary(fixed, hits, choices, pmf, curves, simulation):
    decision_counts = {label: sum(row["beta_markov_decision"] == label for row in choices)
                       for label in ("beta_only", "markov_only", "both_above", "both_below")}
    by_threshold = {}
    for threshold in THRESHOLDS:
        table = [row for row in choices if row["threshold"] == threshold]
        by_threshold[str(float(threshold))] = {
            key: sum(row["beta_markov_decision"] == key for row in table)
            for key in decision_counts
        }
    selected = [(F("0.05"), F("0.2"), n, 3) for n in N_GRID]
    selected += [(F("0.01"), F("0.2"), 100, 3), (F("0.01"), F("0.05"), 20, 5),
                 (F("0.20"), F("0.60"), 200, 2), (F("0.01"), F("0.6"), 100, 3)]
    return {
        "environment": {"python": platform.python_version(), "numpy": np.__version__,
                        "scipy": scipy.__version__, "sympy": sympy.__version__,
                        "matplotlib": matplotlib.__version__},
        "rows": {"blocks": len(fixed), "window": len(hits), "thresholds": len(choices),
                 "full_pmf": len(pmf), "curves": len(curves), "monte_carlo": len(simulation)},
        "symbolic_checks": symbolic_checks(), "numeric_cross_checks": cross_validate_grid(),
        "grid_order": grid_order(hits),
        "order_by_N": {n: grid_order([row for row in hits if row["N"] == n]) for n in N_GRID},
        "order_by_r": {r: grid_order([row for row in hits if row["r"] == r]) for r in R_GRID},
        "decision_counts": decision_counts, "by_threshold": by_threshold,
        "tier_disagreements": sum(
            sum(row["markov"] >= x for x in THRESHOLDS) !=
            sum(row["beta"] >= x for x in THRESHOLDS) for row in hits),
        "threshold_iid_differs": {m: sum(row[f"iid_differs_from_{m}"] for row in choices)
                                  for m in ("markov", "beta")},
        "largest_block_ratio": max(fixed, key=lambda row: row["beta_over_markov"]),
        "largest_beta_excess": max(hits, key=lambda row: row["beta_minus_markov"]),
        "largest_markov_excess": min(hits, key=lambda row: row["beta_minus_markov"]),
        "selected_window_cases": [row for row in hits if
                                  (row["p"], row["rho"], row["N"], row["r"]) in selected],
        "rare_window_order": grid_order([row for row in hits if row["p"] == F(".01")
                                          and row["rho"] > 0]),
        "max_normalized_regret": {
            key: max(choices, key=lambda row: row[key])
            for key in ("regret_if_markov_true_beta_action_per_L",
                        "regret_if_beta_true_markov_action_per_L")
        },
        "first_beta_to_markov_signs": [
            {"p": p, "rho": rho, "r": r,
             "first_markov_above_beta_in_curve": next(
                 (row["N"] for row in curves if row["p"] == p and row["rho"] == rho
                  and row["r"] == r and row["markov"] > row["beta"]), None)}
            for p, rho, r in CURVE_CASES
        ],
        "simulation": {"seed": SEED, "replicates_per_cell": REPLICATES,
                       "tests_passed": sum(row["passes"] for row in simulation),
                       "min_binomial_p": min(row["binomial_p"] for row in simulation)},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    with (output / "unittest.txt").open("w", encoding="utf-8") as log:
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(RunRiskTests)
        outcome = unittest.TextTestRunner(stream=log, verbosity=2).run(suite)
    if not outcome.wasSuccessful():
        raise SystemExit(f"Unit tests failed. See {output / 'unittest.txt'}")
    fixed, hits = fixed_grid(), hit_grid()
    curves, pmf = horizon_curves(), maximum_distributions(hits)
    choices, simulation = decisions(hits), monte_carlo()
    boundaries = management_boundaries()
    for name, rows in (("fixed_blocks", fixed), ("window_grid", hits),
                       ("horizon_curves", curves), ("maximum_pmf", pmf),
                       ("threshold_decisions", choices), ("monte_carlo", simulation),
                       ("management_boundaries", boundaries)):
        write_csv(output / f"{name}.csv", rows)
    checks = summary(fixed, hits, choices, pmf, curves, simulation)
    checks["automated_test_groups"] = outcome.testsRun
    checks["rows"]["boundary_brackets"] = len(boundaries)
    checks["boundary_bracket_width"] = float(F(1, 2**26))
    (output / "study_summary.json").write_text(
        json.dumps(checks, default=json_value, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8")
    from plots import all_figures

    all_figures(output / "figures", fixed, hits, curves, pmf, choices, boundaries)
    print(f"Validated and wrote results to {output}", flush=True)


if __name__ == "__main__":
    main()
