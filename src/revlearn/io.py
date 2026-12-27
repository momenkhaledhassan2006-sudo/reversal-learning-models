"""Data containers and CSV input/output.

Expected long-format CSV (one row per trial):

    subject, trial, choice, reward [, best_option] [, true_model]

* choice      : 0 / 1 (which of the two options was chosen)
* reward      : 0 / 1
* best_option : (optional) 0 / 1, the objectively better option on that trial.
                Needed only for posterior-predictive checks / reversal-aligned plots.
* true_model  : (optional) ground-truth generating model for simulated cohorts.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .task import Schedule, schedule_from_best


@dataclass
class SubjectData:
    subject: str
    choices: np.ndarray
    rewards: np.ndarray
    schedule: Schedule | None = None
    true_model: str | None = None


def _validate_binary_column(series: pd.Series, col_name: str) -> np.ndarray:
    vals = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)
    if vals.size == 0 or not np.all(np.isfinite(vals)):
        raise ValueError(f"Column '{col_name}' must contain finite 0/1 values without NaNs")
    if not np.all((vals == 0.0) | (vals == 1.0)):
        raise ValueError(f"Column '{col_name}' must contain only 0 and 1 values")
    return vals.astype(int)


def load_csv(path: str, p_high: float = 0.8) -> list[SubjectData]:
    if not (0.5 < float(p_high) <= 1.0):
        raise ValueError(f"p_high must lie in (0.5, 1.0]; got {p_high}")
    df = pd.read_csv(path)
    need = {"subject", "trial", "choice", "reward"}
    missing = need - set(df.columns)
    if missing:
        raise ValueError(f"CSV is missing required columns: {sorted(missing)}")
    if df.duplicated(subset=["subject", "trial"]).any():
        raise ValueError("CSV contains duplicate (subject, trial) rows.")
    out = []
    for sid, g in df.sort_values(["subject", "trial"]).groupby("subject", sort=False):
        choices = _validate_binary_column(g["choice"], "choice")
        rewards = _validate_binary_column(g["reward"], "reward")
        sched = None
        if "best_option" in g:
            best = _validate_binary_column(g["best_option"], "best_option")
            sched = schedule_from_best(best, p_high)
        tm = None
        if "true_model" in g:
            unique_models = g["true_model"].dropna().astype(str).unique()
            if len(unique_models) > 1:
                raise ValueError(f"Subject '{sid}' has inconsistent true_model values: {unique_models.tolist()}")
            tm = str(unique_models[0]) if len(unique_models) == 1 else None
        out.append(SubjectData(str(sid), choices, rewards, sched, tm))
    return out


def to_dataframe(subjects: list[SubjectData]) -> pd.DataFrame:
    rows = []
    for s in subjects:
        T = len(s.choices)
        d = pd.DataFrame({"subject": s.subject, "trial": np.arange(T), "choice": s.choices, "reward": s.rewards})
        if s.schedule is not None:
            d["best_option"] = s.schedule.best
        if s.true_model is not None:
            d["true_model"] = s.true_model
        rows.append(d)
    return pd.concat(rows, ignore_index=True)
