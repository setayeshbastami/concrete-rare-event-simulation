"""Importance sampling estimate of the rare-event probability."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Tuple

import numpy as np
from scipy import integrate, optimize, stats

import config
from accept_reject import NormalProposal


@dataclass
class ISEstimate:
    N: int
    p_hat: float
    variance: float
    std_error: float
    ci_low: float
    ci_high: float
    abs_error: float
    rel_error: float
    effective_sample_size: float


def build_is_proposal(
    threshold: float,
    data_std: float,
    tail_scale: float = 1.0,
) -> NormalProposal:
    sigma_q = float(data_std * tail_scale)
    mu_q = float(threshold)
    return NormalProposal(mu=mu_q, sigma=sigma_q)


def second_moment(
    target_pdf: Callable[[np.ndarray], np.ndarray],
    proposal: NormalProposal,
    threshold: float,
) -> float:
    """Second moment of the weighted indicator: integral of f(x)^2 / q(x) over 0 < x < t."""
    x = np.linspace(0.0, threshold, 20_001)
    with np.errstate(divide="ignore", over="ignore"):
        log_q = stats.norm.logpdf(x, proposal.mu, proposal.sigma)
        values = np.exp(2.0 * np.log(target_pdf(x)) - log_q)
    return float(integrate.simpson(values, x=x))


def exact_variance_reduction(
    target_pdf: Callable[[np.ndarray], np.ndarray],
    proposal: NormalProposal,
    threshold: float,
    p_true: float,
) -> float:
    """Variance of crude Monte Carlo divided by the variance of importance sampling."""
    return p_true * (1.0 - p_true) / (second_moment(target_pdf, proposal, threshold) - p_true**2)


def optimize_proposal(
    target_pdf: Callable[[np.ndarray], np.ndarray], threshold: float
) -> NormalProposal:
    """Normal proposal with the smallest possible variance.

    The variance is (second moment - p^2) / N, so it is enough to minimize the
    second moment, and the unknown p is not needed.
    """
    # Start from the mean and std of the target inside the critical region
    x = np.linspace(0.0, threshold, 20_001)
    f = target_pdf(x)
    mean = np.sum(x * f) / np.sum(f)
    std = np.sqrt(np.sum((x - mean) ** 2 * f) / np.sum(f))

    def objective(params: np.ndarray) -> float:
        return np.log(second_moment(target_pdf, NormalProposal(params[0], np.exp(params[1])), threshold))

    best = optimize.minimize(
        objective, [mean, np.log(std)], method="Nelder-Mead", options={"xatol": 1e-8, "fatol": 1e-12}
    )
    return NormalProposal(mu=float(best.x[0]), sigma=float(np.exp(best.x[1])))


def describe_proposal(
    target_pdf: Callable[[np.ndarray], np.ndarray],
    proposal: NormalProposal,
    threshold: float,
    p_true: float,
) -> Dict[str, float]:
    """Exact properties of the proposal, by numerical integration over 0 < x < t."""
    q = stats.norm(proposal.mu, proposal.sigma)
    grid = np.linspace(0.0, threshold, 100_001)
    return {
        "proposal_mu": proposal.mu,
        "proposal_sigma": proposal.sigma,
        "prob_below_zero": float(q.cdf(0.0)),
        "prob_between_zero_and_threshold": float(q.cdf(threshold) - q.cdf(0.0)),
        "largest_weight_below_threshold": float(np.max(target_pdf(grid) / proposal.pdf(grid))),
        "exact_variance_reduction_factor": exact_variance_reduction(
            target_pdf, proposal, threshold, p_true
        ),
    }


def threshold_study(
    target_pdf: Callable[[np.ndarray], np.ndarray],
    target_ppf: Callable[[float], float],
    data_std: float,
    rng: np.random.Generator,
) -> Tuple[Dict[str, list], float]:
    """Variance reduction for events from rare to common, and the break-even probability."""
    rows: Dict[str, list] = {
        "p": [],
        "threshold": [],
        "vrf_simple_exact": [],
        "vrf_simple_simulated": [],
        "vrf_optimized_exact": [],
        "vrf_optimized_simulated": [],
    }
    for p in config.STUDY_PROBABILITIES:
        t = float(target_ppf(p))
        rows["p"].append(p)
        rows["threshold"].append(t)
        for name, proposal in (
            ("simple", build_is_proposal(t, data_std)),
            ("optimized", optimize_proposal(target_pdf, t)),
        ):
            est = is_estimate(target_pdf, proposal, t, config.STUDY_N_SAMPLES, p, rng)
            simulated = p * (1.0 - p) / (config.STUDY_N_SAMPLES * est.variance)
            rows[f"vrf_{name}_exact"].append(exact_variance_reduction(target_pdf, proposal, t, p))
            rows[f"vrf_{name}_simulated"].append(float(simulated))

    def log_vrf(p: float) -> float:
        t = float(target_ppf(p))
        return np.log(exact_variance_reduction(target_pdf, build_is_proposal(t, data_std), t, p))

    return rows, float(optimize.brentq(log_vrf, 0.1, 0.7))


def width_study(
    target_pdf: Callable[[np.ndarray], np.ndarray], threshold: float, p_true: float
) -> Tuple[Dict[str, list], float]:
    """Variance reduction of N(t, sigma^2) for different sigma, and the break-even sigma."""

    def vrf(sigma: float) -> float:
        return exact_variance_reduction(target_pdf, NormalProposal(threshold, sigma), threshold, p_true)

    rows = {"sigma": list(config.STUDY_SIGMAS), "vrf_exact": [vrf(s) for s in config.STUDY_SIGMAS]}
    return rows, float(optimize.brentq(lambda s: np.log(vrf(s)), 0.8, 2.0))


def _indicator(x: np.ndarray, threshold: float, tail: str) -> np.ndarray:
    if tail == "lower":
        return (x < threshold).astype(float)
    return (x > threshold).astype(float)


def is_estimate(
    target_pdf: Callable[[np.ndarray], np.ndarray],
    proposal: NormalProposal,
    threshold: float,
    N: int,
    p_true: float,
    rng: np.random.Generator,
    tail: str = config.RARE_EVENT_TAIL,
    z: float | None = None,
) -> ISEstimate:
    if z is None:
        z = float(stats.norm.ppf(0.5 + config.CONFIDENCE_LEVEL / 2.0))

    x = proposal.sample(N, rng)
    fx = target_pdf(x)
    qx = proposal.pdf(x)
    with np.errstate(divide="ignore", invalid="ignore"):
        w = np.where(qx > 0, fx / qx, 0.0)
    w = np.where(np.isfinite(w), w, 0.0)

    ind = _indicator(x, threshold, tail)
    contributions = ind * w

    p_hat = float(np.mean(contributions))
    var = float(np.var(contributions, ddof=1) / N)
    se = float(np.sqrt(var))

    active = w[ind > 0]
    if active.size > 0 and np.sum(active**2) > 0:
        ess = float((np.sum(active) ** 2) / np.sum(active**2))
    else:
        ess = 0.0

    ci_low = max(0.0, p_hat - z * se)
    ci_high = p_hat + z * se
    abs_error = float(abs(p_hat - p_true))
    rel_error = float(abs_error / p_true) if p_true > 0 else float("nan")

    return ISEstimate(
        N=N,
        p_hat=p_hat,
        variance=var,
        std_error=se,
        ci_low=ci_low,
        ci_high=ci_high,
        abs_error=abs_error,
        rel_error=rel_error,
        effective_sample_size=ess,
    )


def run_is_convergence_study(
    target_pdf: Callable[[np.ndarray], np.ndarray],
    proposal: NormalProposal,
    threshold: float,
    p_true: float,
    rng: np.random.Generator,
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
        "variance": [],
        "empirical_variance": [],
        "std_error": [],
        "ci_low": [],
        "ci_high": [],
        "ci_coverage": [],
        "abs_error_mean": [],
        "rel_error_mean": [],
        "effective_sample_size_mean": [],
    }

    for N in sample_sizes:
        p_hats: List[float] = []
        variances: List[float] = []
        abs_errs: List[float] = []
        rel_errs: List[float] = []
        ess_list: List[float] = []
        covered: List[bool] = []
        n_repetitions = config.N_REPETITIONS[N]

        for _ in range(n_repetitions):
            est = is_estimate(
                target_pdf, proposal, threshold, N, p_true, rng, tail=tail, z=z
            )
            p_hats.append(est.p_hat)
            variances.append(est.variance)
            abs_errs.append(est.abs_error)
            rel_errs.append(est.rel_error)
            ess_list.append(est.effective_sample_size)
            covered.append(est.ci_low <= p_true <= est.ci_high)

        p_hats_arr = np.asarray(p_hats)
        p_mean = float(np.mean(p_hats_arr))
        analytic_var = float(np.mean(variances))
        emp_var = float(np.var(p_hats_arr, ddof=1))
        se = float(np.sqrt(analytic_var))

        results["N"].append(int(N))
        results["repetitions"].append(n_repetitions)
        results["p_hat_mean"].append(p_mean)
        results["variance"].append(analytic_var)
        results["empirical_variance"].append(emp_var)
        results["std_error"].append(se)
        results["ci_low"].append(max(0.0, p_mean - z * se))
        results["ci_high"].append(p_mean + z * se)
        results["ci_coverage"].append(float(np.mean(covered)))
        results["abs_error_mean"].append(float(np.mean(abs_errs)))
        results["rel_error_mean"].append(float(np.nanmean(rel_errs)))
        results["effective_sample_size_mean"].append(float(np.mean(ess_list)))

    return results


def compare_methods(
    mc_results: Dict[str, list], simple: Dict[str, list], optimized: Dict[str, list]
) -> Dict[str, list]:
    mc_var = np.asarray(mc_results["p_hat_analytic_variance"])
    comparison = {
        "N": mc_results["N"],
        "repetitions": mc_results["repetitions"],
        "mc_variance": mc_var.tolist(),
        "mc_abs_error": mc_results["abs_error_mean"],
        "mc_ci_coverage": mc_results["ci_coverage"],
    }
    for name, res in (("simple", simple), ("optimized", optimized)):
        comparison[f"is_{name}_variance"] = res["variance"]
        comparison[f"is_{name}_abs_error"] = res["abs_error_mean"]
        comparison[f"is_{name}_ci_coverage"] = res["ci_coverage"]
        comparison[f"vrf_{name}"] = (mc_var / np.asarray(res["variance"])).tolist()
    return comparison
