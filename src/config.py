"""Settings of the project: paths, rare event, sample sizes and plots."""
from __future__ import annotations

import os

# Reproducibility
RANDOM_SEED: int = 20250704

# Filesystem layout
SRC_DIR: str = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT: str = os.path.dirname(SRC_DIR)

DATA_DIR: str = os.path.join(PROJECT_ROOT, "data")
OUTPUT_DIR: str = os.path.join(PROJECT_ROOT, "output")
FIGURES_DIR: str = os.path.join(OUTPUT_DIR, "figures")
TABLES_DIR: str = os.path.join(OUTPUT_DIR, "tables")
RESULTS_DIR: str = os.path.join(OUTPUT_DIR, "results")

RAW_DATA_XLS: str = os.path.join(DATA_DIR, "Concrete_Data.xls")
CLEAN_DATA_CSV: str = os.path.join(DATA_DIR, "concrete_clean.csv")

# Target variable
TARGET_COLUMN: str = "compressive_strength"
TARGET_UNIT: str = "MPa"

# Rare-event definition
RARE_EVENT_QUANTILE: float = 0.01  # lower 1% tail
RARE_EVENT_TAIL: str = "lower"

# Monte Carlo experiment
MC_SAMPLE_SIZES = [10**3, 10**4, 10**5, 10**6]
N_REPETITIONS = {10**3: 1000, 10**4: 1000, 10**5: 1000, 10**6: 100}
CONFIDENCE_LEVEL: float = 0.95

# Accept-Reject sampling
AR_N_SAMPLES: int = 10**5
AR_INFLATION: float = 1.5  # std of the normal envelope / std of the data
AR_MAX_PROPOSALS: int = 10**8

# Experiment on the width of the envelope
AR_EXP_INFLATIONS = (1.12, 1.15, 1.2, 1.25, 1.5, 2.0, 3.0)
AR_EXP_N_SAMPLES: int = 5 * 10**5

# Study of when importance sampling is worse than crude Monte Carlo
STUDY_PROBABILITIES = (0.001, 0.005, 0.01, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7)
STUDY_SIGMAS = (1.0, 1.1, 1.25, 1.5, 2.0, 3.0, 5.0, 8.0, 12.0, 16.0, 20.0, 30.0)
STUDY_N_SAMPLES: int = 10**6

# Goodness of fit
N_BOOTSTRAP: int = 10_000

# Plotting
FIG_DPI: int = 150
FIG_SIZE = (9, 5.5)
HIST_BINS: int = 40

CANDIDATE_DISTRIBUTIONS = ["gamma", "weibull_min", "lognorm", "norm"]
