"""Accept-reject sampling from the target with a normal envelope, written from scratch."""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable, Dict, Tuple

import numpy as np
from scipy import stats

import config


@dataclass
class NormalProposal:
    mu: float
    sigma: float

    def pdf(self, x: np.ndarray) -> np.ndarray:
        z = (x - self.mu) / self.sigma
        return np.exp(-0.5 * z * z) / (self.sigma * np.sqrt(2.0 * np.pi))

    def sample(self, n: int, rng: np.random.Generator) -> np.ndarray:
        # Box-Muller transform of uniform random numbers
        m = (n + 1) // 2
        u1 = rng.random(m)
        u2 = rng.random(m)
        u1 = np.clip(u1, 1e-300, 1.0)
        radius = np.sqrt(-2.0 * np.log(u1))
        theta = 2.0 * np.pi * u2
        z0 = radius * np.cos(theta)
        z1 = radius * np.sin(theta)
        z = np.concatenate([z0, z1])[:n]
        return self.mu + self.sigma * z


def build_proposal(data: np.ndarray, inflation: float = config.AR_INFLATION) -> NormalProposal:
    mu = float(np.mean(data))
    sigma = float(np.std(data, ddof=1) * inflation)
    return NormalProposal(mu=mu, sigma=sigma)


def compute_scaling_constant(
    target_pdf: Callable[[np.ndarray], np.ndarray],
    proposal: NormalProposal,
    data: np.ndarray,
    grid_size: int = 200_000,
    pad: float = 35.0,
) -> float:
    """Largest value of f/g, with a small safety margin.

    The grid must reach far into the tails: with a narrow envelope, f/g has its
    maximum far outside the range of the data.
    """
    lo = min(np.min(data), proposal.mu - pad * proposal.sigma)
    hi = max(np.max(data), proposal.mu + pad * proposal.sigma)
    grid = np.linspace(lo, hi, grid_size)

    f = target_pdf(grid)
    g = proposal.pdf(grid)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(g > 0, f / g, 0.0)
    ratio = ratio[np.isfinite(ratio)]
    c = float(np.max(ratio))
    return c * 1.005


@dataclass
class AcceptRejectResult:
    samples: np.ndarray
    scaling_constant: float
    n_proposed: int
    n_accepted: int
    empirical_acceptance_rate: float
    theoretical_acceptance_rate: float
    proposal: NormalProposal


def accept_reject_sample(
    target_pdf: Callable[[np.ndarray], np.ndarray],
    proposal: NormalProposal,
    scaling_constant: float,
    n_samples: int,
    rng: np.random.Generator,
    batch_size: int = 200_000,
    max_proposals: int = config.AR_MAX_PROPOSALS,
) -> AcceptRejectResult:
    accepted = np.empty(n_samples, dtype=float)
    n_filled = 0
    n_proposed = 0
    n_accepted_total = 0

    while n_filled < n_samples:
        if n_proposed > max_proposals:
            raise RuntimeError(
                "Accept-Reject exceeded the maximum number of proposals; check the proposal "
                "and scaling constant."
            )
        x = proposal.sample(batch_size, rng)
        u = rng.random(batch_size)
        n_proposed += batch_size

        fx = target_pdf(x)
        gx = proposal.pdf(x)
        with np.errstate(divide="ignore", invalid="ignore"):
            threshold = np.where(gx > 0, fx / (scaling_constant * gx), 0.0)
        keep = u <= threshold
        xs = x[keep]
        n_accepted_total += int(xs.size)

        take = min(xs.size, n_samples - n_filled)
        accepted[n_filled : n_filled + take] = xs[:take]
        n_filled += take

    emp_rate = n_accepted_total / n_proposed
    return AcceptRejectResult(
        samples=accepted,
        scaling_constant=scaling_constant,
        n_proposed=n_proposed,
        n_accepted=n_accepted_total,
        empirical_acceptance_rate=float(emp_rate),
        theoretical_acceptance_rate=float(1.0 / scaling_constant),
        proposal=proposal,
    )


def run_accept_reject(
    target_pdf: Callable[[np.ndarray], np.ndarray],
    data: np.ndarray,
    n_samples: int,
    rng: np.random.Generator,
    inflation: float = config.AR_INFLATION,
) -> AcceptRejectResult:
    proposal = build_proposal(data, inflation=inflation)
    c = compute_scaling_constant(target_pdf, proposal, data)
    return accept_reject_sample(target_pdf, proposal, c, n_samples, rng)


def ks_against_target(samples: np.ndarray, target_cdf: Callable[[np.ndarray], np.ndarray]) -> Dict[str, float]:
    """K-S test of the generated samples against the (fully known) target distribution."""
    res = stats.ks_1samp(samples, target_cdf)
    return {"ks_stat": float(res.statistic), "ks_pvalue": float(res.pvalue)}


def acceptance_rate_experiment(
    target_pdf: Callable[[np.ndarray], np.ndarray],
    data: np.ndarray,
    inflations: Tuple[float, ...],
    n_samples: int,
    rng: np.random.Generator,
) -> Dict[str, list]:
    rows = {
        "inflation": [],
        "sigma_proposal": [],
        "scaling_constant": [],
        "theoretical_acceptance_rate": [],
        "empirical_acceptance_rate": [],
        "n_proposed": [],
        "time_seconds": [],
    }
    for infl in inflations:
        proposal = build_proposal(data, inflation=infl)
        c = compute_scaling_constant(target_pdf, proposal, data)
        t0 = time.perf_counter()
        # Small batches, so that the number of proposals follows the acceptance rate
        res = accept_reject_sample(target_pdf, proposal, c, n_samples, rng, batch_size=50_000)
        elapsed = time.perf_counter() - t0

        rows["inflation"].append(float(infl))
        rows["sigma_proposal"].append(float(proposal.sigma))
        rows["scaling_constant"].append(float(c))
        rows["theoretical_acceptance_rate"].append(float(1.0 / c))
        rows["empirical_acceptance_rate"].append(res.empirical_acceptance_rate)
        rows["n_proposed"].append(int(res.n_proposed))
        rows["time_seconds"].append(float(elapsed))
    return rows
