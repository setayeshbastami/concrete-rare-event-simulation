"""Crude Monte Carlo estimate of the rare-event probability."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List

import numpy as np
from scipy import stats

import config


@dataclass
class MCEstimate:
    N: int
    p_hat: float
    variance: float
    std_error: float
    ci_low: float
    ci_high: float
    abs_error: float
    rel_error: float
    n_rare: int


def _indicator(samples: np.ndarray, threshold: float, tail: str) -> np.ndarray:
    if tail == "lower":
        return (samples < threshold).astype(float)
    return (samples > threshold).astype(float)


def crude_mc_estimate(
    sampler: Callable[[int], np.ndarray],
    threshold: float,
    N: int,
    p_true: float,
    tail: str = config.RARE_EVENT_TAIL,
    z: float | None = None,
) -> MCEstimate:
    if z is None:
        z = float(stats.norm.ppf(0.5 + config.CONFIDENCE_LEVEL / 2.0))

    x = sampler(N)
    ind = _indicator(x, threshold, tail)
    p_hat = float(np.mean(ind))
    n_rare = int(np.sum(ind))

    var = float(p_hat * (1.0 - p_hat) / N)
    se = float(np.sqrt(var))

    ci_low = max(0.0, p_hat - z * se)
    ci_high = p_hat + z * se

    abs_error = float(abs(p_hat - p_true))
    rel_error = float(abs_error / p_true) if p_true > 0 else float("nan")

    return MCEstimate(
        N=N,
        p_hat=p_hat,
        variance=var,
        std_error=se,
        ci_low=ci_low,
        ci_high=ci_high,
        abs_error=abs_error,
        rel_error=rel_error,
        n_rare=n_rare,
    )


def run_convergence_study(
    sampler: Callable[[int], np.ndarray],
    threshold: float,
    p_true: float,
    sample_sizes: List[int] | None = None,
    tail: str = config.RARE_EVENT_TAIL,
) -> Dict[str, list]:
    if sample_sizes is None:
        sample_sizes = config.MC_SAMPLE_SIZES

    z = float(stats.norm.ppf(0.5 + config.CONFIDENCE_LEVEL / 2.0))

    results = {
        "N": [],
        "repetitions": [],
        "p_hat_mean": [],
        "p_hat_analytic_variance": [],
        "p_hat_empirical_variance": [],
        "std_error": [],
        "ci_low": [],
        "ci_high": [],
        "ci_coverage": [],
        "abs_error_mean": [],
        "rel_error_mean": [],
        "mean_rare_count": [],
    }

    for N in sample_sizes:
        p_hats: List[float] = []
        abs_errs: List[float] = []
        rel_errs: List[float] = []
        rare_counts: List[int] = []
        analytic_vars: List[float] = []
        covered: List[bool] = []
        n_repetitions = config.N_REPETITIONS[N]

        for _ in range(n_repetitions):
            est = crude_mc_estimate(sampler, threshold, N, p_true, tail=tail, z=z)
            p_hats.append(est.p_hat)
            abs_errs.append(est.abs_error)
            rel_errs.append(est.rel_error)
            rare_counts.append(est.n_rare)
            analytic_vars.append(est.variance)
            covered.append(est.ci_low <= p_true <= est.ci_high)

        p_hats_arr = np.asarray(p_hats)
        p_mean = float(np.mean(p_hats_arr))
        emp_var = float(np.var(p_hats_arr, ddof=1))
        analytic_var = float(np.mean(analytic_vars))
        se = float(np.sqrt(analytic_var))

        results["N"].append(int(N))
        results["repetitions"].append(n_repetitions)
        results["p_hat_mean"].append(p_mean)
        results["p_hat_analytic_variance"].append(analytic_var)
        results["p_hat_empirical_variance"].append(emp_var)
        results["std_error"].append(se)
        results["ci_low"].append(max(0.0, p_mean - z * se))
        results["ci_high"].append(p_mean + z * se)
        results["ci_coverage"].append(float(np.mean(covered)))
        results["abs_error_mean"].append(float(np.mean(abs_errs)))
        results["rel_error_mean"].append(float(np.nanmean(rel_errs)))
        results["mean_rare_count"].append(float(np.mean(rare_counts)))

    return results
