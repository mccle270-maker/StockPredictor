"""Feature quality filters used before training and inference."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


def drop_low_quality_features(
    frame: pd.DataFrame,
    *,
    missing_threshold: float = 0.50,
    variance_threshold: float = 1e-12,
    protected_columns: tuple[str, ...] = (),
) -> pd.DataFrame:
    if frame.empty:
        return frame

    keep_columns: list[str] = []
    for column in frame.columns:
        if column in protected_columns:
            keep_columns.append(column)
            continue

        series = frame[column]
        if series.isna().mean() > missing_threshold:
            continue

        numeric = pd.to_numeric(series, errors="coerce")
        if numeric.notna().sum() > 1 and numeric.var() <= variance_threshold:
            continue

        keep_columns.append(column)

    cleaned = frame[keep_columns].copy()
    return cleaned.ffill().bfill().fillna(0)


def summarize_feature_quality(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        return pd.DataFrame(columns=["feature", "missing_pct", "variance"])

    rows = []
    for column in frame.columns:
        numeric = pd.to_numeric(frame[column], errors="coerce")
        rows.append(
            {
                "feature": column,
                "missing_pct": float(frame[column].isna().mean()),
                "variance": float(numeric.var()) if numeric.notna().sum() > 1 else 0.0,
            }
        )
    return pd.DataFrame(rows).sort_values(["missing_pct", "variance"], ascending=[True, False])


def drop_high_correlation_features(
    frame: pd.DataFrame,
    *,
    threshold: float = 0.90,
    protected_columns: tuple[str, ...] = (),
) -> tuple[pd.DataFrame, list[str]]:
    if frame.empty:
        return frame, []

    numeric = frame.apply(pd.to_numeric, errors="coerce")
    corr = numeric.corr().abs()
    protected = set(protected_columns)
    dropped: list[str] = []

    upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
    for column in upper.columns:
        if column in protected:
            continue
        correlated = upper[column][upper[column] > threshold].index.tolist()
        if correlated:
            dropped.append(column)

    kept = frame.drop(columns=dropped, errors="ignore").copy()
    return kept, dropped


def prune_near_zero_gain_features(
    feature_names: list[str],
    gain_importance: pd.Series,
    *,
    min_features: int = 12,
    min_gain: float = 1e-6,
) -> tuple[list[str], list[str]]:
    if not feature_names:
        return [], []

    if gain_importance.empty:
        return list(feature_names), []

    gain_importance = gain_importance.reindex(feature_names).fillna(0.0)
    approved = [name for name in feature_names if float(gain_importance.get(name, 0.0)) > min_gain]

    if len(approved) < min_features:
        approved = gain_importance.sort_values(ascending=False).head(min(min_features, len(feature_names))).index.tolist()

    dropped = [name for name in feature_names if name not in approved]
    return approved, dropped


@dataclass
class FeatureEdgeResult:
    approved_features: list[str]
    correlation_dropped: list[str]
    low_gain_dropped: list[str]
    permutation_ranking: list[dict[str, float | str]]
    shap_ranking: list[dict[str, float | str]]
    gain_ranking: list[dict[str, float | str]]
