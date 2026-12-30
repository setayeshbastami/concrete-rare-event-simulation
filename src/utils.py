"""Helpers for random generators and for saving tables and results."""
from __future__ import annotations

import json
import os
from typing import Any, Dict

import numpy as np
import pandas as pd

import config


def ensure_directories() -> None:
    for path in (
        config.DATA_DIR,
        config.OUTPUT_DIR,
        config.FIGURES_DIR,
        config.TABLES_DIR,
        config.RESULTS_DIR,
    ):
        os.makedirs(path, exist_ok=True)


def get_rng(offset: int = 0) -> np.random.Generator:
    return np.random.default_rng(config.RANDOM_SEED + offset)


def save_table(df: pd.DataFrame, name: str, index: bool = False) -> str:
    ensure_directories()
    path = os.path.join(config.TABLES_DIR, name)
    df.to_csv(path, index=index)
    return path


def save_results(results: Dict[str, Any], name: str) -> str:
    ensure_directories()
    path = os.path.join(config.RESULTS_DIR, name)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2, ensure_ascii=False, default=_json_default)
        fh.write("\n")
    return path


def _json_default(obj: Any) -> Any:
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.ndarray,)):
        return obj.tolist()
    raise TypeError(f"Object of type {type(obj)} is not JSON serialisable")


def banner(title: str) -> None:
    line = "=" * 78
    print(f"\n{line}\n  {title}\n{line}")
