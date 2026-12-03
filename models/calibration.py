"""Calibrated model confidence: "how often were past predictions this strong right?"

Replaces the old XGBoost confidence, which was a fixed ratio of the prediction to an
"uncertainty band" that was itself a fixed % of the prediction, so every prediction
scored exactly 0.463 (see predict_with_uncertainty in src/core/models.py).

Calibration data comes from walk-forward runs (models/walk_forward.py), which only ever
train on the past and test on the following unseen window. For each out-of-sample
prediction we know the model's signal |z| (its vol-scaled output) and whether the
direction was right. We bin |z|, shrink sparse bins toward 50%, force the curve to be
non-decreasing (stronger signal can't mean less likely to be right), and store it.

confidence = pooled_curve(|z|) + shrunk ticker adjustment (ticker's own walk-forward
accuracy vs the pooled accuracy, shrunk by sample size).
"""

from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

from config import MODEL_DIR

CALIBRATION_PATH = MODEL_DIR / "confidence_calibration.json"
UNCALIBRATED_CONFIDENCE = 0.5
_PRIOR_STRENGTH = 50      # pseudo-observations pulling each |z| bin toward 50%
_TICKER_SHRINK = 500      # sample size at which a ticker's own record gets half weight
_cache: dict[str, Any] = {}


def _isotonic_increasing(values: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Pool-adjacent-violators: weighted non-decreasing fit."""
    blocks = [[float(v), float(w), 1] for v, w in zip(values, weights)]
    i = 0
    while i < len(blocks) - 1:
        if blocks[i][0] > blocks[i + 1][0]:
            v1, w1, c1 = blocks[i]
            v2, w2, c2 = blocks[i + 1]
            w = w1 + w2
            blocks[i] = [(v1 * w1 + v2 * w2) / w if w else (v1 + v2) / 2, w, c1 + c2]
            del blocks[i + 1]
            i = max(i - 1, 0)
        else:
            i += 1
    out: list[float] = []
    for v, _, c in blocks:
        out.extend([v] * c)
    return np.array(out)


def build_calibration(
    predictions_by_ticker: dict[str, Iterable[dict[str, Any]]],
    *,
    horizon: int = 5,
    n_bins: int = 10,
) -> dict[str, Any]:
    """predictions_by_ticker: {ticker: [{"predicted_return": z, "correct": 0/1}, ...]}."""
    rows = []
    for ticker, preds in predictions_by_ticker.items():
        for p in preds:
            z = p.get("predicted_return")
            if z is None or not math.isfinite(float(z)):
                continue
            rows.append((ticker, abs(float(z)), int(p.get("correct", 0))))
    if not rows:
        raise ValueError("No walk-forward predictions to calibrate from.")
    df = pd.DataFrame(rows, columns=["ticker", "abs_z", "correct"])

    edges = np.unique(np.quantile(df["abs_z"], np.linspace(0, 1, n_bins + 1)))
    df["bin"] = np.clip(np.searchsorted(edges, df["abs_z"], side="right") - 1, 0, len(edges) - 2)
    bins = df.groupby("bin").agg(z_lo=("abs_z", "min"), z_hi=("abs_z", "max"), z_mid=("abs_z", "median"),
                                 hits=("correct", "sum"), n=("correct", "size")).reset_index(drop=True)
    bins["raw_hit_rate"] = bins["hits"] / bins["n"]
    bins["shrunk"] = (bins["hits"] + 0.5 * _PRIOR_STRENGTH) / (bins["n"] + _PRIOR_STRENGTH)
    bins["calibrated"] = _isotonic_increasing(bins["shrunk"].to_numpy(), bins["n"].to_numpy())

    overall = float(df["correct"].mean())
    per_ticker = df.groupby("ticker")["correct"].agg(["mean", "size"])
    return {
        "horizon": horizon,
        "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "n_predictions": int(len(df)),
        "n_tickers": int(df["ticker"].nunique()),
        "overall_accuracy": overall,
        "curve_z": bins["z_mid"].round(4).tolist(),
        "curve_p": bins["calibrated"].round(4).tolist(),
        "bins": bins.round(4).to_dict("records"),
        "tickers": {t: {"accuracy": round(float(r["mean"]), 4), "n": int(r["size"])} for t, r in per_ticker.iterrows()},
        "method": "walk-forward OOS hit rate by |z| decile; shrinkage k=%d; isotonic; ticker shrink %d"
                  % (_PRIOR_STRENGTH, _TICKER_SHRINK),
    }


def save_calibration(calibration: dict[str, Any], path: Path = CALIBRATION_PATH) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(calibration, indent=2))
    _cache.clear()
    return path


def load_calibration(path: Path = CALIBRATION_PATH) -> dict[str, Any] | None:
    key = str(path)
    try:
        mtime = path.stat().st_mtime
    except FileNotFoundError:
        return None
    cached = _cache.get(key)
    if cached and cached[0] == mtime:
        return cached[1]
    data = json.loads(path.read_text())
    _cache[key] = (mtime, data)
    return data


def calibrated_confidence(z: float, ticker: str | None = None, calibration: dict[str, Any] | None = None) -> float:
    """Probability the predicted direction is right, given the model's signal z."""
    cal = calibration if calibration is not None else load_calibration()
    if not cal or z is None or not math.isfinite(float(z)):
        return UNCALIBRATED_CONFIDENCE
    p = float(np.interp(abs(float(z)), cal["curve_z"], cal["curve_p"]))
    if ticker:
        t = (cal.get("tickers") or {}).get(ticker.upper())
        if t and t.get("n"):
            weight = t["n"] / (t["n"] + _TICKER_SHRINK)
            p += weight * (float(t["accuracy"]) - float(cal["overall_accuracy"]))
    return float(min(max(p, 0.0), 1.0))


def is_calibrated() -> bool:
    return load_calibration() is not None
