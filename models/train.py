"""Manual weekly training workflow for per-ticker model artifacts."""

from __future__ import annotations

import logging
import pickle
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_squared_error, r2_score

from config import MODEL_DIR, FeatureSelectionConfig
from data.cache import load_latest_data_quality_snapshot
from data.fetch import refresh_universe
from features.engineer import build_training_dataset, detect_asset_type
from features.filter import drop_high_correlation_features, prune_near_zero_gain_features
from features.selection import (
    FeatureSelectionReport,
    apply_family_caps,
    build_report,
    classify_feature,
    compute_stability,
)
from models.evaluate import compare_model_to_baseline
from src.core.models import cross_validate_model, get_feature_importance, train_on_full_data
from src.data.database import save_backtest_result

_log = logging.getLogger(__name__)

try:
    import shap
    HAS_SHAP = True
except Exception:
    HAS_SHAP = False


def train_ticker_model(
    ticker: str,
    *,
    period: str = "5y",
    model_type: str = "xgb",
    horizon: int = 5,
    refresh: bool = True,
) -> dict[str, Any]:
    # refresh=False when the caller already refreshed this ticker's data (parallel
    # training refreshes once up front instead of once per horizon).
    if refresh:
        refresh_universe([ticker.upper()], period=period)
    feature_frame, target, _raw_target, target_metadata = build_training_dataset(ticker, period=period, horizon=horizon)
    asset_type = detect_asset_type(ticker)
    task = target_metadata.get("task", "reg")

    # Load previous model's feature list for week-over-week stability tracking
    _prev_features: list[str] | None = None
    try:
        _prev_path = MODEL_DIR / f"{ticker.upper()}_h{horizon}.pkl"
        if _prev_path.exists():
            with open(_prev_path, "rb") as _fh:
                _prev_bundle = pickle.load(_fh)
            _prev_features = (
                _prev_bundle.get("approved_feature_columns")
                or _prev_bundle.get("feature_columns")
            )
    except Exception:
        pass

    try:
        _fs_cfg = FeatureSelectionConfig()
    except Exception:
        _fs_cfg = None

    filtered_frame, feature_selection = _select_ticker_features(
        feature_frame, target,
        model_type=model_type,
        task=task,
        ticker=ticker.upper(),
        previous_features=_prev_features,
        fs_config=_fs_cfg,
    )
    X = filtered_frame.values
    y = target.reindex(filtered_frame.index).values
    feature_names = list(filtered_frame.columns)

    metrics = cross_validate_model(X, y, model_type=model_type, task=task, n_splits=5, horizon=horizon)
    model = train_on_full_data(X, y, model_type=model_type, task=task)
    importances = get_feature_importance(model, feature_names).head(15).to_dict()

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model_path = MODEL_DIR / f"{ticker.upper()}_h{horizon}.pkl"

    with open(model_path, "wb") as handle:
        pickle.dump(
            {
                "ticker": ticker.upper(),
                "model_type": model_type,
                "trained_at": datetime.utcnow().isoformat(),
                "horizon": horizon,
                "asset_type": asset_type,
                "feature_columns": feature_names,
                "approved_feature_columns": feature_selection["approved_features"],
                "feature_selection": feature_selection,
                "metrics": metrics,
                "model": model,
                "target_metadata": target_metadata,
                # Legacy key kept so old inference code reading vol_scaled_target still works
                "vol_scaled_target": target_metadata.get("target_type") == "vol_scaled_forward_return",
            },
            handle,
        )

    comparison = compare_model_to_baseline(ticker, metrics, horizon=horizon)
    layer1_quality = load_latest_data_quality_snapshot(ticker, stage="layer1")
    layer2_quality = load_latest_data_quality_snapshot(ticker, stage="layer2_features")
    save_backtest_result(
        ticker=ticker.upper(),
        model_type=model_type,
        horizon=horizon,
        period=period,
        metrics={
            "accuracy": comparison["candidate_metrics"].get("direction_accuracy") or comparison["candidate_metrics"].get("accuracy"),
            "sharpe_ratio": comparison["baseline"].get("sharpe_ratio"),
            "num_predictions": len(y),
        },
        results={
            "asset_type": asset_type,
            "top_features": importances,
            "feature_selection": feature_selection,
            "comparison": comparison,
            "data_quality": {
                "layer1": layer1_quality,
                "layer2_features": layer2_quality,
            },
        },
    )

    return {
        "ticker": ticker.upper(),
        "model_type": model_type,
        "asset_type": asset_type,
        "model_path": str(model_path),
        "metrics": metrics,
        "top_features": importances,
        "feature_selection": feature_selection,
        "comparison": comparison,
        "data_quality": {
            "layer1": layer1_quality,
            "layer2_features": layer2_quality,
        },
    }


def train_universe(tickers: list[str], *, period: str = "5y", model_type: str = "xgb", horizon: int = 5) -> list[dict[str, Any]]:
    return [train_ticker_model(ticker, period=period, model_type=model_type, horizon=horizon) for ticker in tickers]


def _select_ticker_features(
    feature_frame: pd.DataFrame,
    target: pd.Series,
    *,
    model_type: str,
    task: str = "reg",
    ticker: str = "UNKNOWN",
    previous_features: list[str] | None = None,
    fs_config: FeatureSelectionConfig | None = None,
    correlation_threshold: float = 0.90,
    min_gain: float = 1e-6,
    top_ranked_features: int = 30,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    cfg = fs_config or FeatureSelectionConfig()
    min_features: int = 12 if cfg.legacy_min_12_features else cfg.min_features
    max_features: int = cfg.max_features

    split_idx = max(int(len(feature_frame) * 0.8), min_features + 1)
    split_idx = min(split_idx, len(feature_frame) - 1)
    if split_idx <= 0:
        raise ValueError("Not enough samples to run feature selection.")

    # Step 1: Correlation pruning on train-only data
    protected = tuple(
        c for c in feature_frame.columns
        if c.startswith("fund_") or c.startswith("headline_")
    )
    train_only, correlation_dropped = drop_high_correlation_features(
        feature_frame.iloc[:split_idx],
        threshold=correlation_threshold,
        protected_columns=protected,
    )
    survived_cols = list(train_only.columns)
    cleaned = feature_frame[survived_cols].copy()

    X_train = cleaned.iloc[:split_idx].copy()
    X_holdout = cleaned.iloc[split_idx:].copy()
    y_train = target.reindex(cleaned.index).iloc[:split_idx]
    y_holdout = target.reindex(cleaned.index).iloc[split_idx:]

    # Step 2: Scout model gain ranking
    scout_model = train_on_full_data(X_train.values, y_train.values, model_type=model_type, task=task)
    raw_gain = get_feature_importance(scout_model, list(cleaned.columns))
    post_gain_features, low_gain_dropped = prune_near_zero_gain_features(
        list(cleaned.columns),
        raw_gain,
        min_features=min_features,
        min_gain=min_gain,
    )

    # Step 3: Permutation importance on holdout
    post_gain_frame = cleaned[post_gain_features].copy()
    edge_ranking = _compute_feature_edge_ranking(
        model_type=model_type,
        task=task,
        X_train=post_gain_frame.iloc[:split_idx],
        y_train=y_train,
        X_test=post_gain_frame.iloc[split_idx:],
        y_test=y_holdout,
        top_k=top_ranked_features,
    )
    # Features ordered by edge score (highest first) for the downstream gates
    perm_ordered = [row["feature"] for row in edge_ranking["permutation_ranking"]]
    # Ensure any feature that survived gain pruning but wasn't top-k in permutation
    # is still included (at the end, in original order)
    perm_ordered_set = set(perm_ordered)
    perm_ordered += [f for f in post_gain_features if f not in perm_ordered_set]

    # Step 4: Family caps
    cap_dict = cfg.family_caps if cfg.feature_family_caps_enabled else {}
    post_cap_features, cap_rejected = apply_family_caps(perm_ordered, cap_dict)

    # Step 5: Incremental OOS improvement gate
    post_oos_features, oos_rejected, score_trace = _incremental_oos_gate(
        post_cap_features,
        X_train=post_gain_frame.iloc[:split_idx],
        y_train=y_train,
        X_holdout=post_gain_frame.iloc[split_idx:],
        y_holdout=y_holdout,
        model_type=model_type,
        task=task,
        min_improvement=cfg.minimum_incremental_oos_improvement,
        min_features=min_features,
        max_features=max_features,
    )

    # Step 6: Handle min_features — warn but do not force bad features
    if cfg.legacy_min_12_features and len(post_oos_features) < min_features:
        # Legacy behaviour: backfill from gain ranking
        gain_order = [row["feature"] for row in edge_ranking["gain_ranking"]
                      if row["feature"] in post_gain_features]
        for feat in gain_order:
            if feat not in post_oos_features:
                post_oos_features.append(feat)
            if len(post_oos_features) >= min_features:
                break
        for feat in post_gain_features:
            if feat not in post_oos_features:
                post_oos_features.append(feat)
            if len(post_oos_features) >= min_features:
                break

    # Build report and stability
    all_rejected = (
        [{"feature": f, "reason": "family_cap", **{k: v for k, v in r.items() if k != "feature"}}
         for r in cap_rejected for f in [r["feature"]]]
        + [{"feature": f, "reason": "insufficient_oos_improvement", **{k: v for k, v in r.items() if k != "feature"}}
           for r in oos_rejected for f in [r["feature"]]]
    )
    stability = compute_stability(post_oos_features, previous_features)
    report = build_report(
        ticker=ticker,
        selected=post_oos_features,
        rejected=all_rejected,
        score_trace=score_trace,
        stability=stability,
        n_correlation_pruned=len(correlation_dropped),
        n_low_gain_pruned=len(low_gain_dropped),
        n_cap_pruned=len(cap_rejected),
        n_oos_pruned=len(oos_rejected),
        caps=cap_dict,
        min_features=min_features,
    )

    final_frame = cleaned[post_oos_features].copy() if post_oos_features else cleaned.iloc[:, :1].copy()
    report_dict = report.as_dict()
    report_dict.update({
        # Legacy keys kept for backward compat with callers that read these directly
        "pre_permutation_approved_features": post_gain_features,
        "correlation_threshold": correlation_threshold,
        "low_gain_threshold": min_gain,
        "holdout_rows": int(len(X_holdout)),
        "gain_ranking": edge_ranking["gain_ranking"],
        "permutation_ranking": edge_ranking["permutation_ranking"],
        "shap_ranking": edge_ranking["shap_ranking"],
        "feature_family_summary": _build_feature_family_summary(
            post_oos_features,
            gain_ranking=edge_ranking["gain_ranking"],
            permutation_ranking=edge_ranking["permutation_ranking"],
            shap_ranking=edge_ranking["shap_ranking"],
        ),
    })
    return final_frame, report_dict


def _compute_feature_edge_ranking(
    *,
    model_type: str,
    task: str = "reg",
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    top_k: int = 20,
) -> dict[str, list[dict[str, Any]]]:
    if X_test.empty or X_train.empty:
        return {"gain_ranking": [], "permutation_ranking": [], "shap_ranking": []}

    model = train_on_full_data(X_train.values, y_train.values, model_type=model_type, task=task)
    y_pred = model.predict(X_test.values)
    baseline_accuracy = float(np.mean(np.sign(y_pred) == np.sign(y_test.values)))
    baseline_r2 = float(r2_score(y_test.values, y_pred))
    baseline_rmse = float(np.sqrt(mean_squared_error(y_test.values, y_pred)))

    gain = get_feature_importance(model, list(X_train.columns)).sort_values(ascending=False)
    gain_ranking = [
        {"feature": feature, "gain": float(score)}
        for feature, score in gain.head(top_k).items()
    ]

    candidate_features = [row["feature"] for row in gain_ranking] or list(X_train.columns[:top_k])
    perm = permutation_importance(
        model,
        X_test[X_train.columns],
        y_test.values,
        n_repeats=5,
        random_state=42,
        scoring="neg_mean_squared_error",
    )
    perm_series = pd.Series(perm.importances_mean, index=X_train.columns)
    perm_map = {feature: float(perm_series.get(feature, 0.0)) for feature in candidate_features}

    permutation_rows: list[dict[str, Any]] = []
    for feature in candidate_features:
        shuffled = X_test.copy()
        shuffled[feature] = np.random.default_rng(42).permutation(shuffled[feature].values)
        shuffled_pred = model.predict(shuffled[X_train.columns].values)
        accuracy_drop = baseline_accuracy - float(np.mean(np.sign(shuffled_pred) == np.sign(y_test.values)))
        r2_drop = baseline_r2 - float(r2_score(y_test.values, shuffled_pred))
        rmse_increase = float(np.sqrt(mean_squared_error(y_test.values, shuffled_pred))) - baseline_rmse
        edge_score = max(0.0, accuracy_drop) + max(0.0, r2_drop) + max(0.0, rmse_increase)
        permutation_rows.append(
            {
                "feature": feature,
                "gain": float(gain.get(feature, 0.0)),
                "permutation_mse_impact": perm_map.get(feature, 0.0),
                "accuracy_drop": accuracy_drop,
                "r2_drop": r2_drop,
                "rmse_increase": rmse_increase,
                "edge_score": edge_score,
            }
        )

    permutation_rows.sort(key=lambda row: row["edge_score"], reverse=True)

    shap_rows: list[dict[str, Any]] = []
    if HAS_SHAP:
        try:
            explainer = shap.TreeExplainer(model)
            shap_values = explainer.shap_values(X_test[X_train.columns])
            if isinstance(shap_values, list):
                shap_values = shap_values[0]
            shap_mean_series = pd.Series(np.abs(np.asarray(shap_values)).mean(axis=0), index=X_train.columns)
            shap_rows = [
                {"feature": feature, "mean_abs_shap": float(shap_mean_series.get(feature, 0.0))}
                for feature, score in sorted(
                    ((feature, shap_mean_series.get(feature, 0.0)) for feature in candidate_features),
                    key=lambda item: float(item[1]),
                    reverse=True,
                )[:top_k]
            ]
        except Exception:
            shap_rows = []

    return {
        "gain_ranking": gain_ranking,
        "permutation_ranking": permutation_rows[:top_k],
        "shap_ranking": shap_rows,
    }


def _incremental_oos_gate(
    features_ranked: list[str],
    *,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_holdout: pd.DataFrame,
    y_holdout: pd.Series,
    model_type: str,
    task: str,
    min_improvement: float,
    min_features: int,
    max_features: int,
) -> tuple[list[str], list[dict[str, Any]], list[dict[str, Any]]]:
    """Greedy forward feature addition stopping when OOS improvement < min_improvement.

    Features are added in the order of `features_ranked` (highest importance first).
    A feature is kept if adding it improves the holdout direction-accuracy by at
    least `min_improvement`, OR if we haven't yet reached `min_features`.

    Returns
    -------
    selected   : features that passed the gate (in addition order).
    rejected   : list of {feature, reason, improvement, score} dicts.
    score_trace: [{n_features, score, improvement}] for each accepted feature.
    """
    if not features_ranked or X_holdout.empty:
        return list(features_ranked), [], []

    selected: list[str] = []
    rejected: list[dict[str, Any]] = []
    score_trace: list[dict[str, Any]] = []
    prev_score: float = 0.5  # random-direction baseline

    for feat in features_ranked:
        if len(selected) >= max_features:
            rejected.append({"feature": feat, "reason": "max_features_reached"})
            continue

        candidate = selected + [feat]

        # Need ≥ 2 features to fit most models; auto-include the first one
        if len(candidate) < 2:
            selected.append(feat)
            score_trace.append({"n_features": len(selected), "score": prev_score, "improvement": 0.0})
            continue

        # Guard: feature must exist in both train and holdout
        missing = [f for f in candidate if f not in X_train.columns or f not in X_holdout.columns]
        if missing:
            rejected.append({"feature": feat, "reason": "missing_in_split", "missing": missing})
            continue

        try:
            m = train_on_full_data(
                X_train[candidate].values, y_train.values,
                model_type=model_type, task=task,
            )
            preds = m.predict(X_holdout[candidate].values)
            if task == "clf":
                score = float(np.mean(preds == y_holdout.values))
            else:
                score = float(np.mean(np.sign(preds) == np.sign(y_holdout.values)))
        except Exception as exc:
            _log.debug("OOS gate model fit failed for feature %s: %s", feat, exc)
            rejected.append({"feature": feat, "reason": "fit_error", "error": str(exc)})
            continue

        improvement = score - prev_score

        if improvement >= min_improvement or len(selected) < min_features:
            selected.append(feat)
            prev_score = score
            score_trace.append({
                "n_features": len(selected),
                "score": round(score, 6),
                "improvement": round(improvement, 6),
            })
        else:
            rejected.append({
                "feature": feat,
                "reason": "insufficient_oos_improvement",
                "improvement": round(improvement, 6),
                "score": round(score, 6),
                "threshold": min_improvement,
            })

    return selected, rejected, score_trace


def _build_feature_family_summary(
    approved_features: list[str],
    *,
    gain_ranking: list[dict[str, Any]],
    permutation_ranking: list[dict[str, Any]],
    shap_ranking: list[dict[str, Any]],
) -> dict[str, Any]:
    """Build a per-family summary using the canonical 10-family taxonomy."""
    gain_map = {row["feature"]: float(row.get("gain", 0.0)) for row in gain_ranking}
    permutation_map = {row["feature"]: float(row.get("edge_score", 0.0)) for row in permutation_ranking}
    shap_map = {row["feature"]: float(row.get("mean_abs_shap", 0.0)) for row in shap_ranking}

    families: dict[str, dict[str, Any]] = {}
    for feature in approved_features:
        family = classify_feature(feature)
        entry = families.setdefault(family, {"approved_count": 0, "avg_gain": 0.0,
                                              "avg_edge_score": 0.0, "avg_abs_shap": 0.0,
                                              "top_features": []})
        entry["approved_count"] += 1

    for family, entry in families.items():
        fam_feats = [f for f in approved_features if classify_feature(f) == family]
        if fam_feats:
            entry["avg_gain"] = float(np.mean([gain_map.get(f, 0.0) for f in fam_feats]))
            entry["avg_edge_score"] = float(np.mean([permutation_map.get(f, 0.0) for f in fam_feats]))
            entry["avg_abs_shap"] = float(np.mean([shap_map.get(f, 0.0) for f in fam_feats]))
            entry["top_features"] = sorted(
                fam_feats,
                key=lambda f: (permutation_map.get(f, 0.0), gain_map.get(f, 0.0)),
                reverse=True,
            )[:5]

    ranked_families = sorted(
        ({"family": fam} | vals for fam, vals in families.items()),
        key=lambda r: (r["avg_edge_score"], r["avg_gain"], r["approved_count"]),
        reverse=True,
    )
    return {
        "families": ranked_families,
        "top_family": ranked_families[0]["family"] if ranked_families else None,
        "approved_feature_count": len(approved_features),
    }
