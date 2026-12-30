"""All plots of the project."""
from __future__ import annotations

import os
from typing import Callable, Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import gaussian_kde

import config

DIST_LABELS = {"weibull_min": "Weibull", "gamma": "Gamma", "lognorm": "Log-normal", "norm": "Normal"}

plt.rcParams.update(
    {
        "figure.figsize": config.FIG_SIZE,
        "figure.dpi": config.FIG_DPI,
        "savefig.dpi": config.FIG_DPI,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "font.size": 11,
        "axes.titlesize": 13,
        "axes.titleweight": "bold",
    }
)


def _save(fig: plt.Figure, name: str) -> str:
    os.makedirs(config.FIGURES_DIR, exist_ok=True)
    path = os.path.join(config.FIGURES_DIR, name)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_histogram(data: np.ndarray, name: str = "01_histogram.png") -> str:
    fig, ax = plt.subplots()
    ax.hist(
        data,
        bins=config.HIST_BINS,
        density=True,
        color="#4C72B0",
        alpha=0.7,
        edgecolor="white",
        label="Empirical histogram",
    )
    kde = gaussian_kde(data)
    xs = np.linspace(data.min(), data.max(), 400)
    ax.plot(xs, kde(xs), color="#C44E52", lw=2, label="KDE")
    ax.set_title("Distribution of Concrete Compressive Strength")
    ax.set_xlabel(f"Compressive strength ({config.TARGET_UNIT})")
    ax.set_ylabel("Density")
    ax.legend()
    return _save(fig, name)


def plot_boxplot(data: np.ndarray, name: str = "02_boxplot.png") -> str:
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.boxplot(data, patch_artist=True,
               boxprops=dict(facecolor="#55A868", alpha=0.7))
    ax.set_title("Boxplot of Concrete Compressive Strength")
    ax.set_ylabel(f"Compressive strength ({config.TARGET_UNIT})")
    ax.set_xticklabels(["Strength"])
    return _save(fig, name)


def plot_fit(
    data: np.ndarray,
    fits: List,
    best_name: str,
    name: str = "03_distribution_fit.png",
) -> str:
    fig, ax = plt.subplots()
    ax.hist(data, bins=config.HIST_BINS, density=True, color="#B0B0B0",
            alpha=0.55, edgecolor="white", label="Real data")
    xs = np.linspace(data.min(), data.max(), 500)
    colors = ["#C44E52", "#4C72B0", "#55A868", "#8172B3", "#CCB974"]
    for i, f in enumerate(fits):
        lw = 3 if f.name == best_name else 1.6
        ls = "-" if f.name == best_name else "--"
        label = DIST_LABELS[f.name] + (" (best)" if f.name == best_name else "")
        ax.plot(xs, f.pdf(xs), color=colors[i % len(colors)], lw=lw, ls=ls, label=label)
    ax.set_title("Fitted Analytical Distributions vs Real Data")
    ax.set_xlabel(f"Compressive strength ({config.TARGET_UNIT})")
    ax.set_ylabel("Density")
    ax.legend()
    return _save(fig, name)


def plot_qq(
    data: np.ndarray, fit, name: str = "04_qq_plot.png"
) -> str:
    """Q-Q plot of the data against the best fitted distribution."""
    n = data.size
    probs = (np.arange(1, n + 1) - 0.5) / n
    theo = fit.ppf(probs)
    emp = np.sort(data)
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(theo, emp, s=10, color="#4C72B0", alpha=0.6, label="Quantiles")
    lo = min(theo.min(), emp.min())
    hi = max(theo.max(), emp.max())
    ax.plot([lo, hi], [lo, hi], color="#C44E52", lw=2, label="y = x")
    ax.set_title(f"Q-Q Plot: Data vs {DIST_LABELS[fit.name]}")
    ax.set_xlabel("Theoretical quantiles")
    ax.set_ylabel("Empirical quantiles")
    ax.legend()
    return _save(fig, name)


def plot_generated_vs_original(
    data: np.ndarray,
    generated: np.ndarray,
    threshold: float,
    name: str = "05_generated_vs_original.png",
) -> str:
    fig, ax = plt.subplots()
    ax.hist(data, bins=config.HIST_BINS, density=True, color="#4C72B0",
            alpha=0.5, edgecolor="white", label="Original data")
    ax.hist(generated, bins=config.HIST_BINS, density=True, color="#DD8452",
            alpha=0.5, edgecolor="white", label="Accept-Reject samples")
    ax.axvline(threshold, color="#C44E52", ls="--", lw=2,
               label=f"Rare-event threshold = {threshold:.2f}")
    ax.set_title("Accept-Reject Generated Samples vs Original Data")
    ax.set_xlabel(f"Compressive strength ({config.TARGET_UNIT})")
    ax.set_ylabel("Density")
    ax.legend()
    return _save(fig, name)


def plot_acceptance_rate(
    exp: Dict[str, list], name: str = "06_acceptance_rate.png"
) -> str:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))
    x = exp["inflation"]
    ax1.plot(x, exp["theoretical_acceptance_rate"], "s-", ms=9, color="#55A868", label="Theoretical (1/C)")
    ax1.plot(x, exp["empirical_acceptance_rate"], "o--", ms=5, color="#4C72B0", label="Empirical")
    ax1.set_ylim(0, 1)
    ax1.set_ylabel("Acceptance rate")
    ax1.set_title("Acceptance Rate")
    ax1.legend()

    ax2.plot(x, exp["time_seconds"], "^-", color="#C44E52")
    ax2.set_yscale("log")
    ax2.set_ylabel("Computation time (s, log scale)")
    ax2.set_title(f"Time for {config.AR_EXP_N_SAMPLES:,} Accepted Samples")
    for ax in (ax1, ax2):
        ax.set_xlabel("Envelope std / data std")
    return _save(fig, name)


# One style per method, used in all comparison plots
METHOD_STYLES = {
    "Crude Monte Carlo": dict(color="#4C72B0", marker="o", ls="-"),
    "Importance sampling, simple": dict(color="#DD8452", marker="s", ls="--"),
    "Importance sampling, optimized": dict(color="#55A868", marker="^", ls="-."),
}
SIMPLE, OPTIMIZED = "Importance sampling, simple", "Importance sampling, optimized"


def plot_convergence(
    results: Dict[str, Dict[str, list]], p_true: float, name: str = "07_convergence.png"
) -> str:
    fig, ax = plt.subplots()
    ax.axhline(p_true, color="black", ls=":", lw=2, label=f"True p = {p_true:.2f}")
    for shift, (method, res) in zip((0.92, 1.0, 1.08), results.items()):
        mean = np.array(res["p_hat_mean"])
        bars = [mean - np.array(res["ci_low"]), np.array(res["ci_high"]) - mean]
        ax.errorbar(np.array(res["N"]) * shift, mean, yerr=bars, capsize=4, label=method,
                    **METHOD_STYLES[method])
    ax.set_xscale("log")
    ax.set_title("Mean Estimate and 95% Interval of a Single Run")
    ax.set_xlabel("Sample size N (log scale)")
    ax.set_ylabel("Estimated probability")
    ax.legend()
    return _save(fig, name)


def plot_error_loglog(
    results: Dict[str, Dict[str, list]], name: str = "08_error_loglog.png"
) -> Dict[str, float]:
    """Mean absolute error on log-log axes; returns the slope of each method."""
    fig, ax = plt.subplots()
    slopes = {}
    for method, res in results.items():
        N, err = np.array(res["N"], dtype=float), np.array(res["abs_error_mean"])
        slopes[method] = float(np.polyfit(np.log(N), np.log(err), 1)[0])
        ax.loglog(N, err, label=f"{method} (slope = {slopes[method]:.2f})", **METHOD_STYLES[method])
        ref = err[0] * (N / N[0]) ** (-0.5)
        ax.loglog(N, ref, "k:", lw=1, label="Slope -1/2" if len(slopes) == len(results) else None)
    ax.set_title("Log-Log Convergence of the Absolute Error")
    ax.set_xlabel("Sample size N")
    ax.set_ylabel("Mean absolute error")
    ax.legend(fontsize=9.5)
    _save(fig, name)
    return slopes


def plot_variance_comparison(
    comparison: Dict[str, list], name: str = "09_variance_comparison.png"
) -> str:
    fig, ax = plt.subplots()
    for method, column in zip(METHOD_STYLES, ("mc", "is_simple", "is_optimized")):
        ax.loglog(comparison["N"], comparison[f"{column}_variance"], label=method, **METHOD_STYLES[method])
    ax.set_title("Variance of the Estimators")
    ax.set_xlabel("Sample size N")
    ax.set_ylabel("Estimator variance")
    ax.legend()
    return _save(fig, name)


def plot_variance_reduction(
    comparison: Dict[str, list], exact: Dict[str, float], name: str = "10_variance_reduction.png"
) -> str:
    fig, ax = plt.subplots()
    for method, key in ((SIMPLE, "simple"), (OPTIMIZED, "optimized")):
        ax.loglog(comparison["N"], comparison[f"vrf_{key}"], label=method, **METHOD_STYLES[method])
        ax.axhline(exact[key], color="black", ls=":", lw=1.5,
                   label="Exact values" if key == "optimized" else None)
        ax.annotate(f"{exact[key]:.1f}", (comparison["N"][0], exact[key]), xytext=(0, 8),
                    textcoords="offset points")
    ax.set_ylim(1, 1000)
    ax.set_title("Variance Reduction Factor Compared with Crude Monte Carlo")
    ax.set_xlabel("Sample size N")
    ax.set_ylabel("Variance reduction factor (log scale)")
    ax.legend(loc="center right")
    return _save(fig, name)


def plot_is_proposal(
    target_pdf: Callable[[np.ndarray], np.ndarray],
    simple,
    optimized,
    data: np.ndarray,
    threshold: float,
    p_true: float,
    name: str = "11_is_proposal.png",
) -> str:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    xs = np.linspace(simple.mu - 4 * simple.sigma, data.max(), 600)
    ax1.plot(xs, target_pdf(xs), color="#4C72B0", lw=2, label="Target f(x)")
    ax1.plot(xs, simple.pdf(xs), color="#DD8452", lw=2, ls="--", label="Simple proposal")
    ax1.axvline(threshold, color="#C44E52", ls=":", lw=2, label=f"Threshold t = {threshold:.2f}")
    ax1.fill_between(xs, 0, target_pdf(xs), where=(xs < threshold),
                     color="#C44E52", alpha=0.3, label="Critical region")
    ax1.set_title("Target and Simple Proposal")

    zoom = np.linspace(-3, 12, 1501)
    inside = np.linspace(0, threshold, 400)
    ax2.fill_between(inside, 0, target_pdf(inside) / p_true, color="#C44E52", alpha=0.3,
                     label="Ideal proposal f(x)/p")
    ax2.plot(zoom, simple.pdf(zoom), color="#DD8452", lw=2, ls="--", label="Simple proposal")
    ax2.plot(zoom, optimized.pdf(zoom), color="#55A868", lw=2, ls="-.", label="Optimized proposal")
    ax2.axvline(threshold, color="#C44E52", ls=":", lw=2, label=f"Threshold t = {threshold:.2f}")
    ax2.set_title("Proposals near the Critical Region")
    for ax in (ax1, ax2):
        ax.set_xlabel(f"Compressive strength ({config.TARGET_UNIT})")
        ax.set_ylabel("Density")
        ax.legend(fontsize=9.5)
    return _save(fig, name)


def plot_break_even(
    by_threshold: Dict[str, list],
    p_break_even: float,
    by_width: Dict[str, list],
    sigma_break_even: float,
    name: str = "12_break_even.png",
) -> str:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    for method, key in ((SIMPLE, "simple"), (OPTIMIZED, "optimized")):
        style = METHOD_STYLES[method]
        ax1.plot(by_threshold["p"], by_threshold[f"vrf_{key}_exact"], label=method, **style)
    ax1.axvline(p_break_even, color="gray", ls="--", lw=1, label=f"Break-even at p = {p_break_even:.2f}")
    ax1.set_title("Events from Rare to Common")
    ax1.set_xlabel("Probability p of the event")

    ax2.plot(by_width["sigma"], by_width["vrf_exact"], **METHOD_STYLES[SIMPLE], label="Proposal N(t, σ²), p = 0.01")
    ax2.axvline(sigma_break_even, color="gray", ls="--", lw=1,
                label=f"Break-even at σ = {sigma_break_even:.2f}")
    ax2.set_title("Width of the Proposal")
    ax2.set_xlabel(f"Standard deviation σ of the proposal ({config.TARGET_UNIT})")
    for ax in (ax1, ax2):
        ax.set_yscale("log")
        ax.axhline(1, color="black", ls=":", lw=1.5, label="Same variance as crude Monte Carlo")
        ax.set_ylabel("Variance reduction factor (log scale)")
        ax.legend(fontsize=9.5)
    return _save(fig, name)
