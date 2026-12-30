# Rare-Event Estimation for Concrete Strength

How likely is it that a concrete specimen is far too weak? Such events are rare, so ordinary simulation needs many samples to estimate their probability.
This project fits a distribution to real concrete strength data, generates samples with an accept-reject algorithm written from scratch, and compares **crude Monte Carlo** with **importance sampling** for estimating a probability of 1%.

It was the second project of the **Computer Simulation** course at Amirkabir University of Technology (Spring 2026).

![Mean absolute error of the methods on log-log axes](output/figures/08_error_loglog.png)

## Method

1. **Data.** Compressive strength of 1,005 concrete specimens (1,030 rows, minus 25 duplicates).
2. **Model.** Weibull, gamma, normal and log-normal distributions are fitted by maximum likelihood and compared with AIC, BIC and a bootstrap Kolmogorov-Smirnov test.
3. **Rare event.** Strength below the 1% quantile of the fitted distribution, *t* = 5.432 MPa. The true probability is therefore known (*p* = 0.01), and the estimates can be checked against it.
4. **Accept-reject.** Samples of the fitted distribution are generated with a normal envelope and the Box-Muller transform.
5. **Crude Monte Carlo.** *p* is estimated by the share of samples below *t*, for sample sizes from 10³ to 10⁶ with up to 1,000 repeated runs each.
6. **Importance sampling.** Samples are drawn from a normal distribution near the critical region and corrected with weights. Two versions are compared: a *simple* one, centered at *t* with the standard deviation of the data, and an *optimized* one with the smallest possible variance.
7. **Break-even study.** Exact calculation of when importance sampling becomes worse than crude Monte Carlo.

## Key results

**Distribution.** The Weibull distribution (shape 2.309, scale 39.822) fits best. The other three are clearly rejected. The Weibull p-value is only slightly above 0.05, so it is a reasonable approximation but not a perfect one.

| Distribution | AIC | BIC | K-S statistic | Bootstrap p-value |
|---|---|---|---|---|
| Weibull | 8397.02 | 8406.84 | 0.0276 | 0.057 |
| Gamma | 8435.99 | 8445.82 | 0.0579 | < 0.001 |
| Normal | 8463.43 | 8473.26 | 0.0387 | 0.002 |
| Log-normal | 8547.19 | 8557.02 | 0.0914 | < 0.001 |

![Fitted distributions and the data](output/figures/03_distribution_fit.png)

**Accept-reject.** The acceptance rate is 0.661, and the theoretical value is 0.662. The generated samples agree with the target distribution (K-S test, p = 0.394).

**Crude Monte Carlo and importance sampling.** The simple proposal reduces the variance by a factor of 9.8 and the optimized one by a factor of 339. With only 1,000 samples, the optimized version is more precise than crude Monte Carlo with 100,000. The convergence rate is N^(−1/2) for all of them. The table shows the mean relative error:

| N | Crude Monte Carlo | Importance sampling, simple | Importance sampling, optimized |
|---|---|---|---|
| 10³ | 24.99% | 8.07% | 1.38% |
| 10⁴ | 8.11% | 2.49% | 0.41% |
| 10⁵ | 2.52% | 0.82% | 0.14% |
| 10⁶ | 0.82% | 0.24% | 0.04% |

![Proposal distributions and the critical region](output/figures/11_is_proposal.png)

**Confidence intervals.** The 95% intervals of importance sampling contain the true value in 94% to 98% of the runs. For crude Monte Carlo with N = 10³ the coverage is only 92.6%, because each run contains only about 10 rare events.

**When importance sampling is worse.** The advantage shrinks as the event becomes more common. The simple proposal is worse than crude Monte Carlo for probabilities above 0.47. A proposal that is too narrow is also worse (centered at *t*, with a standard deviation below about 1 MPa).

![Variance reduction factor for different event probabilities and proposal widths](output/figures/12_break_even.png)

**Width of the envelope.** The best acceptance rate among the tested widths is 0.78, with 1.2 times the standard deviation of the data. A wider envelope wastes proposals. A slightly narrower one fails quickly: with a factor of 1.12 the rate drops to 0.04 and the computation takes many times longer.

![Acceptance rate and computation time for different envelope widths](output/figures/06_acceptance_rate.png)

<details>
<summary>More plots</summary>

![Estimated probability for each sample size](output/figures/07_convergence.png)

![Variance of the estimators](output/figures/09_variance_comparison.png)

![Variance reduction factor](output/figures/10_variance_reduction.png)

![Generated samples and original data](output/figures/05_generated_vs_original.png)

![Q-Q plot of the data against the Weibull distribution](output/figures/04_qq_plot.png)

![Histogram of the compressive strength](output/figures/01_histogram.png)

![Boxplot of the compressive strength](output/figures/02_boxplot.png)

</details>

### Limitations

- The threshold is a statistical quantile, not an engineering safety limit.
- The data mixes many recipes and ages. All six specimens below the threshold were tested at an age of 3 days, so the event mainly describes young concrete.
- The estimated probability is the one of the fitted model. The uncertainty of the model itself is not included.
- The optimized proposal was found by numerical integration, which is easy for one variable. In problems with many variables, it would have to be estimated, for example from a pilot simulation.

## Report

The written report, with all plots and the analysis, is in [`report/report.pdf`](report/report.pdf).

## Repository structure

```
├── src/
│   ├── main.py                   # runs all steps
│   ├── config.py                 # settings: seed, rare-event level, sample sizes
│   ├── preprocessing.py          # loads and cleans the data
│   ├── distribution_fit.py       # fits the distributions, defines the threshold
│   ├── accept_reject.py          # accept-reject algorithm, experiment on the envelope width
│   ├── monte_carlo.py            # crude Monte Carlo estimator
│   ├── importance_sampling.py    # importance sampling, optimized proposal, break-even study
│   ├── visualization.py          # all plots
│   └── utils.py                  # random generators, saving of results
├── data/
│   ├── Concrete_Data.xls         # original dataset
│   ├── Concrete_Readme.txt       # description and terms of use of the dataset
│   └── concrete_clean.csv        # cleaned data, written by the code
├── output/                       # figures, tables and results, written by the code
├── report/
│   └── report.pdf                # written report
└── requirements.txt
```

## Output files

| File in `output/` | Content |
|---|---|
| `results/summary.json` | Main results at a glance |
| `results/accept_reject_samples.csv` | 100,000 samples generated by the accept-reject algorithm |
| `tables/descriptive_statistics.csv` | Descriptive statistics of all variables |
| `tables/distribution_fit.csv` | Fitted distributions and their quality |
| `tables/acceptance_rate_experiment.csv` | Acceptance rate and time for different envelope widths |
| `tables/monte_carlo_results.csv` | Crude Monte Carlo for each sample size |
| `tables/importance_sampling_simple.csv`, `tables/importance_sampling_optimized.csv` | Importance sampling for each sample size |
| `tables/method_comparison.csv` | Variance, error and interval coverage of all methods |
| `tables/threshold_study.csv`, `tables/proposal_width_study.csv` | Break-even study |

## How to run

```bash
pip install -r requirements.txt
python src/main.py
```

Python 3.10 or newer is required. The whole run takes one to two minutes. The random seeds are fixed, so every run gives the same results, except for the measured computation times.

## Data

[Concrete Compressive Strength](https://archive.ics.uci.edu/dataset/165/concrete+compressive+strength) dataset from the UCI Machine Learning Repository, licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The required citation is in [`data/Concrete_Readme.txt`](data/Concrete_Readme.txt). The code removes duplicated rows and renames the columns.

## Tools

Python, NumPy, pandas, SciPy, Matplotlib

## Author

Setayesh Bastami ([@setayeshbastami](https://github.com/setayeshbastami))
