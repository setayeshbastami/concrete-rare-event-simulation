"""Runs all steps: data, distribution fit, accept-reject, Monte Carlo, importance sampling."""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

import config
import utils
import preprocessing
import distribution_fit as dfit
import accept_reject as ar
import monte_carlo as mc
import importance_sampling as isamp
import visualization as viz


def main() -> None:
    utils.ensure_directories()

    # 1. Preprocessing + EDA
    utils.banner("STAGE 1: DATA PREPROCESSING & EDA")
    data, df_clean, report = preprocessing.get_target_data()
    print("Cleaning report:", report)

    desc = preprocessing.descriptive_statistics(df_clean)
    utils.save_table(desc, "descriptive_statistics.csv")
    summary = preprocessing.target_summary(data)
    print("Target summary:", summary)

    viz.plot_histogram(data)
    viz.plot_boxplot(data)

    # 2. Distribution fitting + threshold
    utils.banner("STAGE 2: DISTRIBUTION FITTING")
    best, fits, fit_table = dfit.fit_candidates(data, utils.get_rng(offset=5))
    utils.save_table(fit_table, "distribution_fit.csv")
    print(fit_table.to_string(index=False))
    print(f"\nSelected best distribution (lowest AIC): {best.name}")
    print(f"Parameters: {best.params}")

    threshold_info = dfit.compute_threshold(best, data)
    ages = df_clean.loc[df_clean[config.TARGET_COLUMN] < threshold_info["threshold"], "age"]
    threshold_info["ages_below_threshold_days"] = sorted(ages.tolist())
    threshold = threshold_info["threshold"]
    p_true = threshold_info["p_analytic"]
    print("Threshold info:", threshold_info)

    viz.plot_fit(data, fits, best.name)
    viz.plot_qq(data, best)

    # 3. Accept-Reject sampling (from scratch)
    utils.banner("STAGE 3: ACCEPT-REJECT SAMPLING")
    rng = utils.get_rng(offset=1)
    ar_res = ar.run_accept_reject(best.pdf, data, config.AR_N_SAMPLES, rng)
    ar_summary = {
        "scaling_constant_C": ar_res.scaling_constant,
        "theoretical_acceptance_rate": ar_res.theoretical_acceptance_rate,
        "empirical_acceptance_rate": ar_res.empirical_acceptance_rate,
        "n_proposed": ar_res.n_proposed,
        "n_accepted": ar_res.n_accepted,
        "proposal_mu": ar_res.proposal.mu,
        "proposal_sigma": ar_res.proposal.sigma,
        "samples_vs_target": ar.ks_against_target(ar_res.samples, best.cdf),
    }
    print("Accept-Reject summary:", ar_summary)

    np.savetxt(
        os.path.join(config.RESULTS_DIR, "accept_reject_samples.csv"),
        ar_res.samples,
        fmt="%.6f",
        header=config.TARGET_COLUMN,
        comments="",
    )

    viz.plot_generated_vs_original(data, ar_res.samples, threshold)

    rng_exp = utils.get_rng(offset=2)
    ar_exp = ar.acceptance_rate_experiment(
        best.pdf, data, inflations=config.AR_EXP_INFLATIONS,
        n_samples=config.AR_EXP_N_SAMPLES, rng=rng_exp,
    )
    utils.save_table(pd.DataFrame(ar_exp), "acceptance_rate_experiment.csv")
    viz.plot_acceptance_rate(ar_exp)

    # 4. Standard Monte Carlo
    utils.banner("STAGE 4: STANDARD MONTE CARLO")
    mc_proposal = ar.build_proposal(data)
    mc_C = ar.compute_scaling_constant(best.pdf, mc_proposal, data)
    mc_rng = utils.get_rng(offset=3)

    def target_sampler(n: int) -> np.ndarray:
        # Batches of about the expected number of proposals
        res = ar.accept_reject_sample(best.pdf, mc_proposal, mc_C, n, mc_rng,
                                      batch_size=int(1.05 * mc_C * n) + 100)
        return res.samples

    mc_results = mc.run_convergence_study(target_sampler, threshold, p_true)
    utils.save_table(pd.DataFrame(mc_results), "monte_carlo_results.csv")
    print(pd.DataFrame(mc_results).to_string(index=False))

    # 5. Importance Sampling
    utils.banner("STAGE 5: IMPORTANCE SAMPLING")
    data_std = float(np.std(data, ddof=1))
    proposals = {
        "simple": isamp.build_is_proposal(threshold, data_std),
        "optimized": isamp.optimize_proposal(best.pdf, threshold),
    }
    is_results, is_summary = {}, {}
    for offset, (name, proposal) in zip((4, 6), proposals.items()):
        is_results[name] = isamp.run_is_convergence_study(
            best.pdf, proposal, threshold, p_true, utils.get_rng(offset=offset)
        )
        utils.save_table(pd.DataFrame(is_results[name]), f"importance_sampling_{name}.csv")
        is_summary[name] = isamp.describe_proposal(best.pdf, proposal, threshold, p_true)
        print(f"\nProposal '{name}':", is_summary[name])
        print(pd.DataFrame(is_results[name]).to_string(index=False))

    viz.plot_is_proposal(best.pdf, proposals["simple"], proposals["optimized"], data, threshold, p_true)

    # 6. Comparison + convergence figures
    utils.banner("STAGE 6: METHOD COMPARISON")
    comparison = isamp.compare_methods(mc_results, is_results["simple"], is_results["optimized"])
    utils.save_table(pd.DataFrame(comparison), "method_comparison.csv")
    print(pd.DataFrame(comparison).to_string(index=False))

    by_method = {
        "Crude Monte Carlo": mc_results,
        viz.SIMPLE: is_results["simple"],
        viz.OPTIMIZED: is_results["optimized"],
    }
    viz.plot_convergence(by_method, p_true)
    slopes = viz.plot_error_loglog(by_method)
    viz.plot_variance_comparison(comparison)
    viz.plot_variance_reduction(
        comparison, {name: s["exact_variance_reduction_factor"] for name, s in is_summary.items()}
    )

    # 7. When is importance sampling worse than crude Monte Carlo?
    utils.banner("STAGE 7: BREAK-EVEN STUDY")
    by_threshold, p_break_even = isamp.threshold_study(best.pdf, best.ppf, data_std, utils.get_rng(offset=7))
    by_width, sigma_break_even = isamp.width_study(best.pdf, threshold, p_true)
    utils.save_table(pd.DataFrame(by_threshold), "threshold_study.csv")
    utils.save_table(pd.DataFrame(by_width), "proposal_width_study.csv")
    print(pd.DataFrame(by_threshold).to_string(index=False))
    print(pd.DataFrame(by_width).to_string(index=False))
    print(f"Break-even: p = {p_break_even:.4f}, sigma = {sigma_break_even:.4f}")
    viz.plot_break_even(by_threshold, p_break_even, by_width, sigma_break_even)

    results = {
        "cleaning_report": report,
        "target_summary": summary,
        "best_distribution": {"name": best.name, "params": list(best.params),
                               "aic": best.aic, "bic": best.bic,
                               "ks_stat": best.ks_stat,
                               "ks_pvalue_bootstrap": best.ks_pvalue},
        "threshold": threshold_info,
        "accept_reject": ar_summary,
        "importance_sampling_proposals": is_summary,
        "loglog_slopes": slopes,
        "break_even": {"p_simple_proposal": p_break_even, "sigma_proposal_at_threshold": sigma_break_even},
    }
    utils.save_results(results, "summary.json")

    utils.banner("PIPELINE COMPLETE")
    print(f"Figures saved to : {config.FIGURES_DIR}")
    print(f"Tables saved to  : {config.TABLES_DIR}")
    print(f"Results saved to : {config.RESULTS_DIR}")


if __name__ == "__main__":
    main()
