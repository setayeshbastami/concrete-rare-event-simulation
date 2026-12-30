"""Fits candidate distributions and defines the rare-event threshold."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy import stats

import config


@dataclass
class FittedDistribution:
    name: str
    dist: stats.rv_continuous
    params: Tuple[float, ...]
    loglik: float
    aic: float
    bic: float
    ks_stat: float
    ks_pvalue: float

    frozen: stats.rv_continuous = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self.frozen = self.dist(*self.params)

    def pdf(self, x: np.ndarray) -> np.ndarray:
        return self.frozen.pdf(x)

    def cdf(self, x: np.ndarray) -> np.ndarray:
        return self.frozen.cdf(x)

    def ppf(self, q: np.ndarray) -> np.ndarray:
        return self.frozen.ppf(q)


FIXED_LOCATION = ("gamma", "weibull_min", "lognorm")


def _fit_params(name: str, data: np.ndarray) -> Tuple[float, ...]:
    kwargs = {"floc": 0.0} if name in FIXED_LOCATION else {}
    return getattr(stats, name).fit(data, **kwargs)


def _fit_weibull_fast(data: np.ndarray) -> Tuple[float, float, float]:
    """Maximum likelihood fit of the Weibull distribution (location 0) with Newton's method.

    Gives the same result as scipy, but fast enough for the bootstrap.
    """
    y = np.log(data)
    y_max = y.max()
    k = 1.2 / y.std()
    for _ in range(50):
        w = np.exp(k * (y - y_max))
        m1 = np.sum(w * y) / np.sum(w)
        m2 = np.sum(w * y * y) / np.sum(w)
        step = (m1 - 1.0 / k - y.mean()) / (m2 - m1**2 + 1.0 / k**2)
        k -= step
        if abs(step) < 1e-10:
            break
    scale = np.exp(y_max + np.log(np.mean(np.exp(k * (y - y_max)))) / k)
    return float(k), 0.0, float(scale)


def _ks_statistic(data: np.ndarray, frozen) -> float:
    u = frozen.cdf(np.sort(data))
    i = np.arange(1, u.size + 1)
    return float(max(np.max(i / u.size - u), np.max(u - (i - 1) / u.size)))


def _bootstrap_ks_pvalue(name: str, params: Tuple[float, ...], ks_stat: float, n: int,
                         rng: np.random.Generator) -> float:
    """P-value of the K-S statistic when the parameters are estimated from the data.

    The standard K-S p-value assumes known parameters and is far too large here.
    Instead, samples are simulated from the fitted distribution and refitted.
    """
    dist = getattr(stats, name)
    exceed = 0  # samples with a K-S statistic at least as large as the observed one
    for _ in range(config.N_BOOTSTRAP):
        sample = dist.rvs(*params, size=n, random_state=rng)
        refit = _fit_weibull_fast(sample) if name == "weibull_min" else _fit_params(name, sample)
        exceed += _ks_statistic(sample, dist(*refit)) >= ks_stat
    return (exceed + 1) / (config.N_BOOTSTRAP + 1)


def _fit_single(name: str, data: np.ndarray, rng: np.random.Generator) -> FittedDistribution:
    dist = getattr(stats, name)

    params = _fit_params(name, data)

    frozen = dist(*params)
    loglik = float(np.sum(frozen.logpdf(data)))

    # The location is fixed at zero for the positive distributions, so it is not counted
    k = len(params) - (1 if name in FIXED_LOCATION else 0)
    n = data.size
    aic = 2 * k - 2 * loglik
    bic = k * np.log(n) - 2 * loglik

    ks_stat = _ks_statistic(data, frozen)
    ks_p = _bootstrap_ks_pvalue(name, params, ks_stat, n, rng)

    return FittedDistribution(
        name=name,
        dist=dist,
        params=tuple(float(p) for p in params),
        loglik=loglik,
        aic=float(aic),
        bic=float(bic),
        ks_stat=float(ks_stat),
        ks_pvalue=float(ks_p),
    )


def fit_candidates(
    data: np.ndarray, rng: np.random.Generator, candidates: List[str] | None = None
) -> Tuple[FittedDistribution, List[FittedDistribution], pd.DataFrame]:
    if candidates is None:
        candidates = config.CANDIDATE_DISTRIBUTIONS

    data = np.asarray(data, dtype=float)
    fits: List[FittedDistribution] = []
    for name in candidates:
        fits.append(_fit_single(name, data, rng))

    fits.sort(key=lambda f: f.aic)
    best = fits[0]

    table = pd.DataFrame(
        {
            "distribution": [f.name for f in fits],
            "params": [", ".join(f"{p:.4f}" for p in f.params) for f in fits],
            "loglik": [f.loglik for f in fits],
            "AIC": [f.aic for f in fits],
            "BIC": [f.bic for f in fits],
            "KS_stat": [f.ks_stat for f in fits],
            "KS_pvalue_bootstrap": [f.ks_pvalue for f in fits],
        }
    )
    return best, fits, table


def compute_threshold(fit: FittedDistribution, data: np.ndarray) -> Dict[str, float]:
    q = config.RARE_EVENT_QUANTILE
    threshold = float(fit.ppf(q))
    p_analytic = float(fit.cdf(threshold))  # == q by construction
    p_empirical = float(np.mean(data < threshold))
    return {
        "quantile": q,
        "threshold": threshold,
        "p_analytic": p_analytic,
        "p_empirical_raw_data": p_empirical,
        "n_below_threshold": int(np.sum(data < threshold)),
        "tail": config.RARE_EVENT_TAIL,
    }
