"""Manual weekly training workflow for per-ticker model artifacts."""

from __future__ import annotations

import json
import pickle
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_squared_error, r2_score

from config import MODEL_DIR
from data.cache import load_latest_data_quality_snapshot
from data.fetch import refresh_universe
from features.engineer import build_training_dataset, detect_asset_type
from features.filter import drop_high_correlation_features, prune_near_zero_gain_features
from models.evaluate import compare_model_to_baseline
from src.core.models import cross_validate_model, get_feature_importance, train_on_full_data
from src.data.database import save_backtest_result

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
) -> dict[str, Any]:
    refresh_universe([ticker.upper()], period=period)
    feature_frame, target = build_training_dataset(ticker, period=period, horizon=horizon)
    asset_type = detect_asset_type(ticker)
    filtered_frame, feature_selection = _select_ticker_features(feature_frame, target, model_type=model_type)
    X = filtered_frame.values
    y = target.reindex(filtered_frame.index).values
    feature_names = list(filtered_frame.columns)

    metrics = cross_validate_model(X, y, model_type=model_type, task="reg", n_splits=5)
    model = train_on_full_data(X, y, model_type=model_type, task="reg")
    importances = get_feature_importance(model, feature_names).head(15).to_dict()

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model_path = MODEL_DIR / f"{ticker.upper()}.pkl"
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
    correlation_threshold: float = 0.90,
    min_gain: float = 1e-6,
    min_features: int = 12,
    top_ranked_features: int = 20,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    cleaned = feature_frame.copy()
    protected = tuple(column for column in cleaned.columns if column.startswith("fund_") or column.startswith("headline_"))
    cleaned, correlation_dropped = drop_high_correlation_features(
        cleaned,
        threshold=correlation_threshold,
        protected_columns=protected,
    )

    split_idx = max(int(len(cleaned) * 0.8), min_features + 1)
    split_idx = min(split_idx, len(cleaned) - 1)
    if split_idx <= 0:
        raise ValueError("Not enough samples to run feature selection.")

    X_train = cleaned.iloc[:split_idx].copy()
    X_test = cleaned.iloc[split_idx:].copy()
    y_train = target.reindex(cleaned.index).iloc[:split_idx]
    y_test = target.reindex(cleaned.index).iloc[split_idx:]

    scout_model = train_on_full_data(X_train.values, y_train.values, model_type=model_type, task="reg")
    raw_gain = get_feature_importance(scout_model, list(cleaned.columns))
    approved_features, low_gain_dropped = prune_near_zero_gain_features(
        list(cleaned.columns),
        raw_gain,
        min_features=min_features,
        min_gain=min_gain,
    )
    approved_frame = cleaned[approved_features].copy()

    edge_ranking = _compute_feature_edge_ranking(
        model_type=model_type,
        X_train=approved_frame.iloc[:split_idx],
        y_train=y_train,
        X_test=approved_frame.iloc[split_idx:],
        y_test=y_test,
        top_k=top_ranked_features,
    )
    final_approved_features, permutation_dropped = _gate_features_by_holdout_edge(
        approved_features,
        edge_ranking["permutation_ranking"],
        gain_ranking=edge_ranking["gain_ranking"],
        min_features=min_features,
    )
    approved_frame = approved_frame[final_approved_features].copy()

    family_summary = _build_feature_family_summary(
        final_approved_features,
        gain_ranking=edge_ranking["gain_ranking"],
        permutation_ranking=edge_ranking["permutation_ranking"],
        shap_ranking=edge_ranking["shap_ranking"],
    )
    return approved_frame, {
        "approved_features": final_approved_features,
        "pre_permutation_approved_features": approved_features,
        "correlation_threshold": correlation_threshold,
        "correlation_dropped": correlation_dropped,
        "low_gain_threshold": min_gain,
        "low_gain_dropped": low_gain_dropped,
        "holdout_rows": int(len(X_test)),
        "permutation_edge_dropped": permutation_dropped,
        "gain_ranking": edge_ranking["gain_ranking"],
        "permutation_ranking": edge_ranking["permutation_ranking"],
        "shap_ranking": edge_ranking["shap_ranking"],
        "feature_family_summary": family_summary,
    }


def _compute_feature_edge_ranking(
    *,
    model_type: str,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    top_k: int = 20,
) -> dict[str, list[dict[str, Any]]]:
    if X_test.empty or X_train.empty:
        return {"gain_ranking": [], "permutation_ranking": [], "shap_ranking": []}

    model = train_on_full_data(X_train.values, y_train.values, model_type=model_type, task="reg")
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


def _gate_features_by_holdout_edge(
    approved_features: list[str],
    permutation_ranking: list[dict[str, Any]],
    *,
    gain_ranking: list[dict[str, Any]],
    min_features: int,
) -> tuple[list[str], list[str]]:
    if not approved_features:
        return [], []

    positive_edge = {
        row["feature"]
        for row in permutation_ranking
        if float(row.get("edge_score", 0.0)) > 0.0
    }
    final_features = [feature for feature in approved_features if feature in positive_edge]

    if len(final_features) < min_features:
        gain_order = [row["feature"] for row in gain_ranking if row["feature"] in approved_features]
        for feature in gain_order:
            if feature not in final_features:
                final_features.append(feature)
            if len(final_features) >= min_features:
                break

    if len(final_features) < min_features:
        for feature in approved_features:
            if feature not in final_features:
                final_features.append(feature)
            if len(final_features) >= min_features:
                break

    dropped = [feature for feature in approved_features if feature not in final_features]
    return final_features, dropped


def _build_feature_family_summary(
    approved_features: list[str],
    *,
    gain_ranking: list[dict[str, Any]],
    permutation_ranking: list[dict[str, Any]],
    shap_ranking: list[dict[str, Any]],
) -> dict[str, Any]:
    approved_set = set(approved_features)
    gain_map = {row["feature"]: float(row.get("gain", 0.0)) for row in gain_ranking}
    permutation_map = {row["feature"]: float(row.get("edge_score", 0.0)) for row in permutation_ranking}
    shap_map = {row["feature"]: float(row.get("mean_abs_shap", 0.0)) for row in shap_ranking}

    families: dict[str, dict[str, Any]] = {}
    for feature in approved_features:
        family = _feature_family(feature)
        entry = families.setdefault(
            family,
            {
                "approved_count": 0,
                "avg_gain": 0.0,
                "avg_edge_score": 0.0,
                "avg_abs_shap": 0.0,
                "top_features": [],
            },
        )
        entry["approved_count"] += 1

    for family, entry in families.items():
        family_features = [feature for feature in approved_features if _feature_family(feature) == family]
        if family_features:
            entry["avg_gain"] = float(np.mean([gain_map.get(feature, 0.0) for feature in family_features]))
            entry["avg_edge_score"] = float(np.mean([permutation_map.get(feature, 0.0) for feature in family_features]))
            entry["avg_abs_shap"] = float(np.mean([shap_map.get(feature, 0.0) for feature in family_features]))
            ranked = sorted(
                family_features,
                key=lambda feature: (
                    permutation_map.get(feature, 0.0),
                    gain_map.get(feature, 0.0),
                    shap_map.get(feature, 0.0),
                ),
                reverse=True,
            )
            entry["top_features"] = ranked[:5]

    ranked_families = sorted(
        (
            {"family": family} | values
            for family, values in families.items()
        ),
        key=lambda row: (row["avg_edge_score"], row["avg_gain"], row["approved_count"]),
        reverse=True,
    )
    return {
        "families": ranked_families,
        "top_family": ranked_families[0]["family"] if ranked_families else None,
        "approved_feature_count": len(approved_set),
    }


def _feature_family(feature_name: str) -> str:
    if feature_name.startswith("fund_"):
        return "fundamentals"
    if feature_name.startswith("headline_"):
        return "headlines"
    if feature_name.startswith("regime_") or feature_name in {"vix", "t10y", "term_spread", "unrate", "cpi", "oas", "fed_funds"}:
        return "macro"
    if feature_name.startswith("gbm_"):
        return "model_context"
    if feature_name.startswith("rel_") or feature_name.endswith("_spx"):
        return "relative_market"
    return "price_technical"
