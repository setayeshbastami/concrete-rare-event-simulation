"""Loads and cleans the concrete data and describes the target variable."""
from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import pandas as pd

import config
import utils


_COLUMN_KEYWORDS = {
    "cement": "cement",
    "blast": "blast_furnace_slag",
    "fly ash": "fly_ash",
    "water": "water",
    "superplasticizer": "superplasticizer",
    "coarse": "coarse_aggregate",
    "fine": "fine_aggregate",
    "age": "age",
    "compressive strength": config.TARGET_COLUMN,
}


def _rename_columns(df: pd.DataFrame) -> pd.DataFrame:
    rename_map: Dict[str, str] = {}
    for col in df.columns:
        low = str(col).lower()
        for keyword, clean in _COLUMN_KEYWORDS.items():
            if keyword in low:
                rename_map[col] = clean
                break
    df = df.rename(columns=rename_map)
    return df


def load_raw() -> pd.DataFrame:
    return _rename_columns(pd.read_excel(config.RAW_DATA_XLS, engine="calamine"))


def clean(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, int]]:
    report: Dict[str, int] = {}
    report["n_rows_raw"] = int(len(df))

    # 1. Missing values
    n_missing = int(df.isna().sum().sum())
    report["n_missing_cells"] = n_missing
    df = df.dropna().reset_index(drop=True)
    report["n_rows_after_dropna"] = int(len(df))

    # 2. Duplicated samples
    n_dupes = int(df.duplicated().sum())
    report["n_duplicated_rows"] = n_dupes
    df = df.drop_duplicates().reset_index(drop=True)
    report["n_rows_after_dedup"] = int(len(df))

    # 3. Invalid values
    target = config.TARGET_COLUMN
    invalid_mask = ~(df[target] > 0) | ~np.isfinite(df[target])
    report["n_invalid_target"] = int(invalid_mask.sum())
    df = df.loc[~invalid_mask].reset_index(drop=True)

    report["n_rows_clean"] = int(len(df))
    return df, report


def descriptive_statistics(df: pd.DataFrame) -> pd.DataFrame:
    desc = df.describe().T
    desc["skew"] = df.skew(numeric_only=True)
    desc["kurtosis"] = df.kurtosis(numeric_only=True)
    desc = desc.rename_axis("feature").reset_index()
    return desc


def target_summary(values: np.ndarray) -> Dict[str, float]:
    values = np.asarray(values, dtype=float)
    return {
        "count": int(values.size),
        "mean": float(np.mean(values)),
        "std": float(np.std(values, ddof=1)),
        "min": float(np.min(values)),
        "q01": float(np.quantile(values, 0.01)),
        "q05": float(np.quantile(values, 0.05)),
        "median": float(np.median(values)),
        "q95": float(np.quantile(values, 0.95)),
        "max": float(np.max(values)),
        "skewness": float(pd.Series(values).skew()),
        "kurtosis": float(pd.Series(values).kurtosis()),
    }


def get_target_data(cache: bool = True) -> Tuple[np.ndarray, pd.DataFrame, Dict[str, int]]:
    df_raw = load_raw()
    df_clean, report = clean(df_raw)

    if cache:
        utils.ensure_directories()
        df_clean.to_csv(config.CLEAN_DATA_CSV, index=False)

    target_values = df_clean[config.TARGET_COLUMN].to_numpy(dtype=float)
    return target_values, df_clean, report
