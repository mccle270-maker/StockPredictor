"""Main Streamlit dashboard for the Stock Predictor."""

from __future__ import annotations

import sys
from pathlib import Path

# Ensure the project root is on sys.path regardless of where streamlit is invoked from.
_PROJECT_ROOT = Path(__file__).parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import pandas as pd
import streamlit as st

from models.infer import load_latest_inference_results
from pipeline import run_pipeline
from trader.auto_trader import AutoTrader
from ui.components import (
    build_decision_rationale,
    confidence_bar,
    decision_card_html,
    feature_drivers_panel,
    fundamentals_row,
    macro_bar,
    signal_strength_panel,
    strategy_card,
)
from ui.backtest_tab import (
    build_drawdown_chart,
    build_equity_chart,
    build_rolling_returns_chart,
    build_ticker_accuracy_chart,
    format_metrics_row,
)
from ui.portfolio_tab import build_allocation_chart, load_portfolio_view
from ui.stock_tab import build_price_chart, list_available_tickers, load_stock_view
from ui import insights

_MODE_RULES = {
    "Conservative": "Min confidence 60%  ·  No shorts  ·  Dampened weights",
    "Risky": "Min confidence 45%  ·  Shorts enabled  ·  Boosted weights",
    "Model-Driven": "Min confidence 35%  ·  Shorts enabled  ·  Pure model weighting",
}

_HORIZON_LABELS = {1: "1D", 5: "5D", 10: "10D"}
_HORIZON_NOTES = {
    1: "Next trading day — scalp / very short-term momentum",
    5: "~1 week — weekly option expiry window",
    10: "~2 weeks — slightly longer swing / 2-week expiry",
}


def render_app() -> None:
    st.set_page_config(page_title="Stock Predictor", layout="wide")

    # ── Session state defaults ─────────────────────────────────────────────────
    if "auto_trader" not in st.session_state:
        st.session_state["auto_trader"] = None
    if "portfolio_paper_trader" not in st.session_state:
        st.session_state["portfolio_paper_trader"] = None
    if "portfolio_paper_tickers" not in st.session_state:
        st.session_state["portfolio_paper_tickers"] = []
    if "portfolio_paper_mode" not in st.session_state:
        st.session_state["portfolio_paper_mode"] = ""
    if "tickers_input" not in st.session_state:
        st.session_state["tickers_input"] = "AAPL,MSFT,NVDA"
    if "walk_forward_results" not in st.session_state:
        st.session_state["walk_forward_results"] = {}

    # ── Saved tickers (from trained models) ───────────────────────────────────
    from config import MODEL_DIR as _MODEL_DIR
    _saved_tickers = sorted({
        p.stem.rsplit("_h", 1)[0]
        for p in _MODEL_DIR.glob("*_h*.pkl")
    })

    # ── Top bar: ticker input + Run ────────────────────────────────────────────
    top_left, top_mid, top_right = st.columns([5, 1.5, 1.5])
    with top_left:
        tickers_raw = st.text_input(
            "Tickers",
            value=st.session_state["tickers_input"],
            placeholder="e.g. AAPL, MSFT, NVDA  — or pick from saved below",
            label_visibility="collapsed",
        )
    with top_mid:
        run_clicked = st.button("Run Pipeline", type="primary", width="stretch")
    with top_right:
        refresh_all_clicked = st.button(
            "Refresh all",
            width="stretch",
            help="Re-run the pipeline for every ticker that has stored predictions: "
            "fetches the latest prices, news and fundamentals, then re-predicts.",
        )

    # ── Saved ticker picker ────────────────────────────────────────────────────
    if _saved_tickers:
        _picker_cols = st.columns([6, 1, 1])
        with _picker_cols[0]:
            _selected_saved = st.multiselect(
                "Saved tickers",
                options=_saved_tickers,
                default=[],
                placeholder="Pick from your saved/trained tickers…",
                label_visibility="collapsed",
                key="saved_ticker_picker",
            )
        with _picker_cols[1]:
            if st.button("Add to Input", width="stretch"):
                _existing = [t.strip().upper() for t in tickers_raw.split(",") if t.strip()]
                _merged = list(dict.fromkeys(_existing + [t.upper() for t in _selected_saved]))
                st.session_state["tickers_input"] = ", ".join(_merged[:10])
                st.rerun()
        with _picker_cols[2]:
            if st.button("All Saved", width="stretch"):
                st.session_state["tickers_input"] = ", ".join(_saved_tickers[:10])
                st.rerun()

    # Build final ticker list from text input (multiselect just populates the input)
    tickers = [t.strip().upper() for t in tickers_raw.split(",") if t.strip()][:10]
    if tickers_raw != st.session_state["tickers_input"]:
        st.session_state["tickers_input"] = tickers_raw

    # ── Sidebar: pipeline settings only ───────────────────────────────────────
    with st.sidebar:
        st.markdown("## Settings")
        capital = st.number_input("Capital ($)", min_value=1000.0, value=10000.0, step=1000.0)
        run_mode = st.selectbox("Portfolio Mode", ["Conservative", "Risky", "Model-Driven"], index=0)
        period = st.selectbox("Data Period", ["6mo", "1y", "2y", "3y", "5y"], index=1)
        model_type = st.selectbox("Model Type", ["xgb", "rf", "gbrt", "linreg"], index=0)

        st.markdown("---")
        st.markdown("## Train Models")
        st.caption(
            "Type any ticker above and train before running. "
            "Models are saved per ticker per horizon."
        )
        train_horizons = st.multiselect(
            "Horizons to train",
            [1, 5, 10],
            default=[5],
            key="train_horizons",
        )
        train_clicked = st.button("Train on Current Tickers", width="stretch")

        if train_clicked:
            if not tickers:
                st.sidebar.warning("Enter at least one ticker above.")
            elif not train_horizons:
                st.sidebar.warning("Select at least one horizon.")
            else:
                from models.train import train_ticker_model
                for h in train_horizons:
                    with st.spinner(f"Training {model_type} h={h} for {', '.join(tickers)}…"):
                        for tkr in tickers:
                            try:
                                result = train_ticker_model(
                                    tkr,
                                    period=period,
                                    model_type=model_type,
                                    horizon=h,
                                )
                                metrics = result.get("metrics", {})
                                acc = (
                                    metrics.get("direction_accuracy")
                                    or metrics.get("accuracy")
                                    or 0.0
                                )
                                st.sidebar.success(f"{tkr} h={h}: {float(acc):.0%} accuracy")
                            except Exception as exc:
                                st.sidebar.error(f"{tkr} h={h}: {exc}")

        st.markdown("---")
        st.markdown("## Walk-Forward Test")
        st.caption("Rolling OOS evaluation — more reliable than CV score.")
        wf_horizon = st.selectbox("WF Horizon", [1, 5, 10], index=1, key="wf_horizon")
        wf_clicked = st.button("Run Walk-Forward", width="stretch")

        if wf_clicked:
            if not tickers:
                st.sidebar.warning("Enter at least one ticker above.")
            else:
                from models.walk_forward import run_walk_forward_for_ticker
                for wf_tkr in tickers:
                    with st.spinner(f"Walk-forward: {wf_tkr} h={wf_horizon}…"):
                        try:
                            wf_result = run_walk_forward_for_ticker(
                                wf_tkr,
                                period=period,
                                model_type=model_type,
                                horizon=wf_horizon,
                            )
                            st.session_state["walk_forward_results"][wf_tkr] = wf_result
                            oos_acc = wf_result["accuracy"]
                            n_folds = wf_result["fold_count"]
                            st.sidebar.success(f"{wf_tkr}: {oos_acc:.0%} OOS ({n_folds} folds)")
                        except Exception as exc:
                            st.sidebar.error(f"{wf_tkr}: {exc}")

        st.markdown("---")
        st.markdown("## Auto-Trader")
        start_auto = st.button("Start (dry run)", width="stretch")
        stop_auto = st.button("Stop", width="stretch")

    pipeline_tickers = tickers
    if refresh_all_clicked:
        pipeline_tickers = list_available_tickers()
        run_clicked = True
    if run_clicked and not pipeline_tickers:
        st.warning("Enter at least one ticker before running the pipeline.")
    elif run_clicked:
        _spin_label = (
            f"Refreshing all {len(pipeline_tickers)} tickers — this can take several minutes…"
            if refresh_all_clicked
            else f"Running pipeline for {', '.join(pipeline_tickers)}…"
        )
        with st.spinner(_spin_label):
            try:
                result = run_pipeline(
                    pipeline_tickers,
                    capital=capital,
                    mode=run_mode,
                    period=period,
                    model_type=model_type,
                )
                st.session_state["last_run_id"] = result["run_id"]
                auto_trained = result.get("auto_trained", [])
                msg = f"Pipeline complete — {len(result['tickers'])} ticker(s) across 1D / 5D / 10D horizons."
                if auto_trained:
                    msg += f" Auto-trained all horizons for: {', '.join(auto_trained)}."
                st.success(msg)
            except Exception as exc:
                st.error(str(exc))

    if start_auto:
        if not tickers:
            st.sidebar.warning("Enter at least one ticker above.")
        else:
            existing_auto = st.session_state.get("auto_trader")
            if existing_auto is not None:
                existing_auto.stop()
            trader = AutoTrader(tickers=tickers, capital=float(capital), mode=run_mode)
            trader.start(dry_run=True)
            st.session_state["auto_trader"] = trader
            st.sidebar.info("Auto-trader running (dry run).")

    if stop_auto:
        trader = st.session_state.get("auto_trader")
        if trader is not None:
            trader.stop()
            st.session_state["auto_trader"] = None
        st.sidebar.info("Auto-trader stopped.")

    st.divider()

    # ── Tabs ──────────────────────────────────────────────────────────────────
    overview_tab, stock_tab, portfolio_tab, backtest_tab, peers_tab, alerts_tab = st.tabs(
        ["Overview", "Stock", "Portfolio", "Backtest", "Cheaper peers", "Alerts"]
    )

    with alerts_tab:
        _render_alerts_tab()

    with overview_tab:
        _render_overview_tab()

    # ══════════════════════════════════════════════════════════════════════════
    # STOCK TAB
    # ══════════════════════════════════════════════════════════════════════════
    with stock_tab:
        available = list_available_tickers()
        if not available:
            st.info("No stored inference results yet — add tickers above and click Run Pipeline.")
        else:
            # Ticker selector
            sel_col, _ = st.columns([3, 7])
            with sel_col:
                selected = st.selectbox("Select ticker", available, label_visibility="collapsed")

            view = load_stock_view(selected)
            inference = view["latest_inference"]
            raw = view["raw_prediction"] if isinstance(view["raw_prediction"], dict) else {}
            strategy = view.get("strategy") or {}
            scorecard = view.get("strategy_scorecard") or {}
            horizon_preds = view.get("horizon_predictions") or {}

            last_close = float(inference.get("last_close") or 0.0)
            price_target_5d = float(inference.get("predicted_price_target") or 0.0)
            direction = str(inference.get("predicted_direction") or "neutral")
            confidence = float(inference.get("confidence_score") or 0.0)
            _psc = view.get("prediction_scorecard") or {}
            accuracy = float(_psc.get("direction_accuracy") or inference.get("accuracy_score") or 0.0)
            pred_return = float(raw.get("pred_next_ret") or 0.0)

            # ── Decision Card (full width) ────────────────────────────────────
            _ranked = (raw.get("feature_selection") or {}).get("permutation_ranking") or []
            _feature_vals = view.get("feature_values") or {}
            _headlines = view["headlines"]
            _hl_risk_avg = float(_headlines["risk_score"].mean()) if not _headlines.empty else 0.0
            _macro = view.get("macro_latest") or {}
            _rationale = build_decision_rationale(
                direction=direction,
                confidence=confidence,
                accuracy=accuracy,
                top_features=_ranked,
                feature_values=_feature_vals,
                headlines_risk_avg=_hl_risk_avg,
                macro=_macro,
            )
            _equity_action = str(strategy.get("equity_strategy") or "Hold / no position")
            _options_action = str(strategy.get("options_strategy") or "No options setup")
            _hedge_action = str(strategy.get("hedge_strategy") or "No hedge needed")
            _total_scored = int(_psc.get("total_scored") or 0)
            st.markdown(
                decision_card_html(
                    ticker=selected,
                    direction=direction,
                    confidence=confidence,
                    accuracy=accuracy,
                    total_scored=_total_scored,
                    last_close=last_close,
                    price_target=price_target_5d,
                    equity_action=_equity_action,
                    options_action=_options_action,
                    hedge_action=_hedge_action,
                    rationale=_rationale,
                ),
                unsafe_allow_html=True,
            )

            _prices = view["prices"]
            if not _prices.empty:
                _as_of = pd.to_datetime(_prices.index.max()).strftime("%b %d, %Y")
                st.caption(
                    f"Prices as of the {_as_of} close. The model uses daily closing prices, "
                    "so today's intraday moves show up after the market closes and you refresh."
                )

            # ── Low-accuracy model warning ────────────────────────────────────
            if _total_scored >= 30 and 0 < accuracy < 0.50:
                st.warning(
                    f"**No reliable edge detected for {selected}** — model has called direction "
                    f"correctly only **{accuracy:.0%}** of the time across {_total_scored} scored "
                    f"predictions (below 50% = worse than a coin flip). "
                    f"This ticker is excluded from portfolio recommendations until accuracy improves. "
                    f"Consider retraining or removing it from your watchlist."
                )

            # ── 3-horizon comparison row ──────────────────────────────────────
            import math as _math
            h_cols = st.columns(3)
            for col, horizon in zip(h_cols, [1, 5, 10]):
                hdata = horizon_preds.get(horizon)
                payload = hdata.get("payload") if hdata else None
                label = _HORIZON_LABELS[horizon]
                note = _HORIZON_NOTES[horizon]
                with col:
                    if hdata and payload:
                        h_target = float(hdata.get("predicted_price_target") or 0.0)
                        h_return = float(payload.get("pred_next_ret") or 0.0)
                        h_conf = float(hdata.get("confidence_score") or 0.0)
                        h_dir = str(hdata.get("predicted_direction") or "neutral")
                        h_vol = float(payload.get("vol_20d") or 0.0)
                        pct = (h_target - last_close) / last_close if last_close > 0 else 0.0
                        dir_color = "#00cc66" if h_dir == "up" else "#ff4444" if h_dir == "down" else "#888"
                        # 1-sigma expected move for this horizon
                        one_sigma = h_vol * _math.sqrt(horizon) if h_vol > 0 else 0.0
                        sigma_line = (
                            f'<div style="font-size:0.76em;color:#888;margin-top:4px">Normal expected swing: ±{one_sigma*100:.1f}%</div>'
                            if one_sigma > 0 else ""
                        )
                        st.markdown(
                            f'<div style="border:1px solid rgba(128,128,128,0.25);border-radius:8px;padding:12px 14px">'
                            f'<div style="font-size:1.1em;font-weight:700;color:{dir_color}">{label}</div>'
                            f'<div style="font-size:0.78em;color:#888;margin-bottom:8px">{note}</div>'
                            f'<div style="font-size:1.5em;font-weight:700">${h_target:,.2f}</div>'
                            f'<div style="font-size:0.9em;color:{dir_color}">{pct:+.2%}</div>'
                            f'<div style="font-size:0.8em;color:#888;margin-top:6px">Confidence: {h_conf:.0%}</div>'
                            f'{sigma_line}'
                            f'</div>',
                            unsafe_allow_html=True,
                        )
                    else:
                        st.markdown(
                            f'<div style="border:1px dashed rgba(128,128,128,0.3);border-radius:8px;padding:12px 14px">'
                            f'<div style="font-size:1.1em;font-weight:700;color:#888">{label}</div>'
                            f'<div style="font-size:0.78em;color:#888;margin-bottom:8px">{note}</div>'
                            f'<div style="font-size:0.88em;color:#888">No model trained yet</div>'
                            f'<div style="font-size:0.76em;color:#888;margin-top:4px">'
                            f'Run Pipeline — auto-trains all horizons</div>'
                            f'</div>',
                            unsafe_allow_html=True,
                        )

            st.markdown("")

            # ── Main 2-column layout ──────────────────────────────────────────
            left_col, right_col = st.columns([6, 4])

            with left_col:
                _indicators = st.pills(
                    "Chart indicators",
                    insights.INDICATOR_OPTIONS,
                    selection_mode="multi",
                    default=["SMA 50"],
                    key="chart_indicators",
                    label_visibility="collapsed",
                )
                chart = build_price_chart(
                    view["prices"],
                    last_close,
                    price_target_5d,
                    pred_return,
                    confidence,
                    horizon=5,
                )
                chart = insights.add_indicator_overlays(chart, view["prices"], _indicators or [])
                st.plotly_chart(chart, width="stretch")

                rsi = float(raw.get("rsi14") or 0.0)
                macd = float(raw.get("macd") or 0.0)
                vol = float(raw.get("vol_20d") or 0.0)
                prob_up = float(raw.get("prob_up") or 0.0)
                rsi_label = "Overbought" if rsi > 70 else ("Oversold" if rsi < 30 else "Neutral")

                ind_cols = st.columns(4)
                ind_cols[0].metric("RSI (14)", f"{rsi:.1f}", rsi_label)
                ind_cols[1].metric("MACD", f"{macd:.3f}")
                ind_cols[2].metric("20D Volatility", f"{vol:.1%}")
                ind_cols[3].metric("P(Up)", f"{prob_up:.0%}")

                st.markdown("---")
                st.markdown("**News & Headline Risk**")
                headlines = view["headlines"]
                if headlines.empty:
                    st.caption("No stored headlines for this ticker.")
                else:
                    # Show claude_classification column only if data has been enriched
                    _hl_cols = ["published_at", "headline", "risk_score", "direction"]
                    _col_cfg = {
                        "risk_score": st.column_config.ProgressColumn(
                            "Risk", min_value=0, max_value=10, format="%.0f"
                        ),
                        "published_at": st.column_config.TextColumn("Published", width="small"),
                        "direction": st.column_config.TextColumn("Bias", width="small"),
                    }
                    if "payload_json" in headlines.columns:
                        import json as _json
                        def _get_claude(pj):
                            try:
                                return _json.loads(pj).get("claude_classification") or ""
                            except Exception:
                                return ""
                        headlines = headlines.copy()
                        headlines["type"] = headlines["payload_json"].apply(_get_claude)
                        if headlines["type"].str.len().sum() > 0:
                            _hl_cols = ["published_at", "headline", "risk_score", "direction", "type"]
                            _col_cfg["type"] = st.column_config.TextColumn("Claude Type", width="medium")
                    display = headlines[_hl_cols].head(8).copy()
                    st.dataframe(
                        display,
                        column_config=_col_cfg,
                        width="stretch",
                        hide_index=True,
                    )

            with right_col:
                # ── Model confidence ─────────────────────────────────────────
                st.markdown("**Model Analysis**")
                st.markdown(confidence_bar(confidence, "Model Confidence"), unsafe_allow_html=True)
                st.markdown(confidence_bar(accuracy, "Historical Accuracy (90d)"), unsafe_allow_html=True)

                # ── Signal strength vs vol ───────────────────────────────────
                vol_20d = float(raw.get("vol_20d") or 0.0)
                sig_html = signal_strength_panel(pred_return, vol_20d, horizon=5)
                if sig_html:
                    st.markdown(sig_html, unsafe_allow_html=True)

                feature_selection = raw.get("feature_selection") or {}
                approved_count = raw.get("approved_feature_count") or len(
                    feature_selection.get("approved_features", [])
                )
                asset_type = str(raw.get("asset_type") or "stock").upper()
                st.markdown(
                    f'<div style="font-size:0.82em;color:#777;margin-bottom:14px">'
                    f'<b>{approved_count}</b> approved features &nbsp;·&nbsp; <b>{asset_type}</b></div>',
                    unsafe_allow_html=True,
                )

                # ── Top 5 feature drivers ────────────────────────────────────
                ranked = feature_selection.get("permutation_ranking", [])
                feature_vals = view.get("feature_values") or {}
                if ranked:
                    st.markdown(
                        feature_drivers_panel(ranked, feature_vals, max_features=5),
                        unsafe_allow_html=True,
                    )
                    st.markdown("")

                # ── Fundamentals ─────────────────────────────────────────────
                fund = view.get("fundamentals") or {}
                fund_html = fundamentals_row(fund)
                if fund_html:
                    st.markdown(fund_html, unsafe_allow_html=True)

                # ── Macro context ────────────────────────────────────────────
                macro = view.get("macro_latest") or {}
                macro_html = macro_bar(macro)
                if macro_html:
                    st.markdown(macro_html, unsafe_allow_html=True)

                st.markdown("---")

                # ── Model Backtest Performance ───────────────────────────────
                psc = view.get("prediction_scorecard") or {}
                total_scored = psc.get("total_scored", 0)
                if total_scored and total_scored > 0:
                    dir_acc = psc.get("direction_accuracy")
                    mae = psc.get("mae")
                    dir_acc_txt = f"{dir_acc:.0%}" if dir_acc is not None else "—"
                    mae_txt = f"{mae * 100:.2f}%" if mae is not None else "—"
                    avg_actual = psc.get("avg_actual_ret")
                    by_h = psc.get("by_horizon") or {}

                    with st.expander(f"Model Backtest ({total_scored} scored predictions)", expanded=False):
                        acc_color = "#00cc66" if (dir_acc or 0) >= 0.55 else "#ffbb33" if (dir_acc or 0) >= 0.48 else "#ff4444"
                        st.markdown(
                            f'<div style="display:flex;gap:16px;margin-bottom:12px;flex-wrap:wrap">'
                            f'<div style="text-align:center;padding:10px 16px;border:1px solid rgba(128,128,128,0.25);border-radius:8px">'
                            f'<div style="font-size:0.75em;color:#888">Direction Accuracy</div>'
                            f'<div style="font-size:1.4em;font-weight:700;color:{acc_color}">{dir_acc_txt}</div>'
                            f'<div style="font-size:0.72em;color:#888">(> 55% = edge)</div>'
                            f'</div>'
                            f'<div style="text-align:center;padding:10px 16px;border:1px solid rgba(128,128,128,0.25);border-radius:8px">'
                            f'<div style="font-size:0.75em;color:#888">Mean Abs Error</div>'
                            f'<div style="font-size:1.4em;font-weight:700">{mae_txt}</div>'
                            f'<div style="font-size:0.72em;color:#888">avg |pred − actual|</div>'
                            f'</div>'
                            f'<div style="text-align:center;padding:10px 16px;border:1px solid rgba(128,128,128,0.25);border-radius:8px">'
                            f'<div style="font-size:0.75em;color:#888">Avg Actual Move</div>'
                            f'<div style="font-size:1.4em;font-weight:700">{(avg_actual or 0)*100:+.2f}%</div>'
                            f'<div style="font-size:0.72em;color:#888">per horizon window</div>'
                            f'</div>'
                            f'</div>',
                            unsafe_allow_html=True,
                        )

                        # Per-horizon breakdown
                        if any(by_h.get(h, {}).get("total_scored", 0) for h in [1, 5, 10]):
                            h_cols = st.columns(3)
                            for hcol, h in zip(h_cols, [1, 5, 10]):
                                hdata = by_h.get(h) or {}
                                hn = hdata.get("total_scored", 0)
                                hacc = hdata.get("direction_accuracy")
                                with hcol:
                                    if hn and hacc is not None:
                                        hacc_color = "#00cc66" if hacc >= 0.55 else "#ffbb33" if hacc >= 0.48 else "#ff4444"
                                        st.markdown(
                                            f'<div style="text-align:center;padding:8px;border:1px solid rgba(128,128,128,0.2);border-radius:6px">'
                                            f'<div style="font-size:0.8em;font-weight:600">{h}D horizon</div>'
                                            f'<div style="font-size:1.1em;color:{hacc_color};font-weight:700">{hacc:.0%}</div>'
                                            f'<div style="font-size:0.7em;color:#888">{hn} samples</div>'
                                            f'</div>',
                                            unsafe_allow_html=True,
                                        )
                                    else:
                                        st.markdown(
                                            f'<div style="text-align:center;padding:8px;border:1px dashed rgba(128,128,128,0.2);border-radius:6px">'
                                            f'<div style="font-size:0.8em;color:#888">{h}D — no data yet</div>'
                                            f'</div>',
                                            unsafe_allow_html=True,
                                        )
                else:
                    with st.expander("Model Backtest (no scored predictions yet)", expanded=False):
                        st.caption(
                            "Predictions are scored automatically once the horizon window has elapsed. "
                            "Run the pipeline regularly and scores will accumulate over days/weeks "
                            "as target dates arrive."
                        )

                # ── Walk-Forward OOS Evaluation ──────────────────────────────
                _wf = st.session_state.get("walk_forward_results", {}).get(selected)
                if _wf:
                    _wf_folds = _wf.get("folds", [])
                    _oos_acc = float(_wf.get("accuracy") or 0.0)
                    _wf_sharpe = float(_wf.get("sharpe") or 0.0)
                    _hc_acc = _wf.get("high_confidence_accuracy")
                    _n_folds = int(_wf.get("fold_count") or 0)
                    _wf_horizon = int(_wf.get("horizon") or 5)
                    _oos_color = "#00cc66" if _oos_acc >= 0.55 else "#ffbb33" if _oos_acc >= 0.48 else "#ff4444"
                    with st.expander(f"Walk-Forward OOS — {_n_folds} folds × h={_wf_horizon}", expanded=True):
                        wf_sum = st.columns(3)
                        wf_sum[0].metric("OOS Accuracy", f"{_oos_acc:.0%}", help="Direction accuracy across all OOS test windows combined")
                        wf_sum[1].metric(
                            "Combined OOS Sharpe",
                            f"{_wf_sharpe:.2f}",
                            help="Annualised Sharpe on all OOS predictions concatenated — more reliable than per-fold average",
                        )
                        _strong_acc = _wf.get("strong_signal_accuracy")
                        wf_sum[2].metric(
                            "Strongest-25% Acc",
                            f"{_strong_acc:.0%}" if _strong_acc is not None else "—",
                            help="Direction accuracy on the quarter of predictions with the biggest predicted move. "
                            "If this isn't clearly above the overall accuracy, signal strength isn't telling you much.",
                        )
                        if _wf_folds:
                            import plotly.graph_objects as _go
                            _fold_nums = list(range(1, len(_wf_folds) + 1))
                            _fold_accs = [f["accuracy"] for f in _wf_folds]
                            _fold_labels = [f"{f['test_start'][:7]}" for f in _wf_folds]
                            _fig = _go.Figure()
                            _fig.add_hline(y=0.5, line_dash="dot", line_color="rgba(128,128,128,0.5)",
                                           annotation_text="50%", annotation_position="left")
                            _fig.add_trace(_go.Scatter(
                                x=_fold_nums,
                                y=_fold_accs,
                                mode="lines+markers",
                                name="OOS Accuracy",
                                line=dict(color=_oos_color, width=2),
                                marker=dict(size=7),
                                text=_fold_labels,
                                hovertemplate="%{text}<br>Accuracy: %{y:.0%}<extra></extra>",
                            ))
                            _fig.update_layout(
                                height=180,
                                margin=dict(l=0, r=0, t=10, b=0),
                                yaxis=dict(
                                    tickformat=".0%",
                                    range=[max(0.25, min(_fold_accs) - 0.05), min(0.85, max(_fold_accs) + 0.05)],
                                ),
                                xaxis_title="Fold",
                                showlegend=False,
                            )
                            st.plotly_chart(_fig, width="stretch")

                            _fold_rows = [
                                {
                                    "Fold": i + 1,
                                    "Test Window": f"{f['test_start'][:10]} → {f['test_end'][:10]}",
                                    "Accuracy": f"{f['accuracy']:.0%}",
                                    "Sharpe": f"{f['sharpe']:.2f}",
                                }
                                for i, f in enumerate(_wf_folds)
                            ]
                            st.dataframe(
                                pd.DataFrame(_fold_rows).set_index("Fold"),
                                width="stretch",
                                hide_index=False,
                            )
                            st.download_button(
                                "Download folds (CSV)",
                                pd.DataFrame(_wf_folds).to_csv(index=False),
                                file_name=f"{selected}_walk_forward_h{_wf_horizon}.csv",
                                mime="text/csv",
                                icon=":material/download:",
                                key="wf_csv",
                            )

                with st.expander("Data Quality"):
                    quality = view["data_quality"]
                    layer1 = quality.get("layer1") or {}
                    layer2 = quality.get("layer2_features") or {}
                    q_cols = st.columns(2)
                    q_cols[0].metric("Layer 1", f"{float(layer1.get('completeness_score') or 0):.0%}")
                    q_cols[1].metric("Layer 2", f"{float(layer2.get('completeness_score') or 0):.0%}")
                    row_count = layer1.get("metrics", {}).get("price_rows", 0)
                    feat_count = layer2.get("metrics", {}).get("feature_columns", 0)
                    st.caption(f"{row_count} price rows · {feat_count} feature columns")
                    source = layer1.get("source_summary") or {}
                    if source:
                        st.caption(
                            f"Prices: {source.get('price_source', 'unknown')}  ·  "
                            f"Fundamentals: {', '.join(source.get('fundamental_sources', [])) or 'none'}"
                        )

    # ══════════════════════════════════════════════════════════════════════════
    # PORTFOLIO TAB
    # ══════════════════════════════════════════════════════════════════════════
    with portfolio_tab:
        port_mode = st.radio(
            "View mode",
            ["Conservative", "Risky", "Model-Driven"],
            horizontal=True,
            key="port_mode_radio",
            label_visibility="collapsed",
        )
        st.caption(_MODE_RULES.get(port_mode, ""))

        # Macro context banner (portfolio-level risk backdrop)
        from data.cache import load_macro_history as _load_macro
        _macro_df = _load_macro()
        if not _macro_df.empty:
            _macro_latest = {k: v for k, v in _macro_df.iloc[-1].items() if v is not None and str(v) != "nan"}
            _macro_html = macro_bar(_macro_latest)
            if _macro_html:
                st.markdown(_macro_html, unsafe_allow_html=True)

        portfolio_view = load_portfolio_view(mode=port_mode, limit=150)
        recommendations = portfolio_view["recommendations"]
        trades = portfolio_view["trade_log"]

        if not recommendations.empty and "as_of_timestamp" in recommendations:
            _run_ts = pd.to_datetime(recommendations["as_of_timestamp"].max())
            _age_days = (pd.Timestamp.utcnow().tz_localize(None) - _run_ts).days
            _run_msg = f"From the latest **{port_mode}** pipeline run on {_run_ts:%b %d, %Y %H:%M} UTC."
            if _age_days >= 3:
                st.warning(
                    f"{_run_msg} That's {_age_days} days old: pick **{port_mode}** in the sidebar's "
                    "Portfolio Mode and click **Refresh all** to rebuild it."
                )
            else:
                st.caption(_run_msg)

        # ── Ticker selector ───────────────────────────────────────────────────
        selected_port_tickers: list[str] = []
        if not recommendations.empty:
            all_port_tickers = sorted(recommendations["ticker"].unique().tolist())
            sel_col, help_col = st.columns([7, 3])
            with sel_col:
                selected_port_tickers = st.multiselect(
                    "Choose stocks for this portfolio",
                    all_port_tickers,
                    default=all_port_tickers,
                    key=f"portfolio_ticker_select_{port_mode}",
                    label_visibility="collapsed",
                    placeholder="Pick tickers to include…",
                )
            with help_col:
                st.caption(f"{len(all_port_tickers)} ticker(s) available — select any subset")

            if selected_port_tickers:
                recommendations = recommendations[
                    recommendations["ticker"].isin(selected_port_tickers)
                ].copy()
                # Re-normalize weights so they sum to 100% for the chosen subset
                total_w = recommendations["target_weight"].sum()
                if total_w > 0:
                    recommendations["target_weight"] = recommendations["target_weight"] / total_w
                    if "capital_allocation" in recommendations.columns:
                        recommendations["capital_allocation"] = recommendations["target_weight"] * capital
            else:
                recommendations = recommendations.iloc[0:0]  # empty — nothing selected

        bullish = int((recommendations["action"] == "Buy").sum()) if not recommendations.empty else 0
        bearish = int((recommendations["action"] == "Short").sum()) if not recommendations.empty else 0
        avg_conf = float(recommendations["confidence_score"].mean()) if not recommendations.empty else 0.0
        deployed = float((recommendations["target_weight"] * capital).sum()) if not recommendations.empty else 0.0

        s_cols = st.columns(5)
        s_cols[0].metric("Positions", len(recommendations))
        s_cols[1].metric("Avg Confidence", f"{avg_conf:.0%}")
        s_cols[2].metric("Long", bullish)
        s_cols[3].metric("Short", bearish)
        s_cols[4].metric("Deployed", f"${deployed:,.0f}")

        # ── Volatility-scaled exits (shared with the paper trader) ───────────
        from portfolio.risk_levels import default_multipliers, price_levels, risk_levels

        _def_stop, _def_take = default_multipliers(port_mode)
        exit_cols = st.columns([2, 2, 6])
        with exit_cols[0]:
            stop_mult = st.number_input(
                "Stop-loss (× typical move)", min_value=0.5, max_value=6.0,
                value=float(_def_stop), step=0.25, key=f"stop_mult_{port_mode}",
            )
        with exit_cols[1]:
            take_mult = st.number_input(
                "Take-profit (× typical move)", min_value=0.5, max_value=10.0,
                value=float(_def_take), step=0.25, key=f"take_mult_{port_mode}",
            )
        with exit_cols[2]:
            st.caption(
                "Each stock gets its own exits, sized to how much it normally moves: "
                "**typical move** = its last 20 days' daily volatility × √5 (the model's 5-day horizon). "
                f"{port_mode} defaults: stop at {_def_stop:g}×, take profit at {_def_take:g}×. "
                "The paper trader uses these same levels."
            )

        st.divider()

        if recommendations.empty:
            st.info(
                f"No stored recommendations for **{port_mode}** mode. "
                "Enter tickers above and click Run Pipeline."
                if not selected_port_tickers and not (portfolio_view["recommendations"].empty)
                else f"No recommendations yet for **{port_mode}** mode. Run the pipeline first."
            )
        else:
            alloc_col, table_col = st.columns([4, 6])

            with alloc_col:
                st.markdown("**Allocation**")
                st.plotly_chart(build_allocation_chart(recommendations), width="stretch")
                st.markdown(
                    '<div style="font-size:0.78em;color:#888;line-height:2">'
                    '<span style="color:#00cc66">■</span> Long &nbsp;&nbsp;'
                    '<span style="color:#ff4444">■</span> Short &nbsp;&nbsp;'
                    '<span style="color:#888">■</span> Hold</div>',
                    unsafe_allow_html=True,
                )

            with table_col:
                st.markdown("**Position Details**")

                # Build "Key Signals" from nested inference payload
                def _top_signals(row_payload: dict) -> str:
                    inner = row_payload.get("payload") or {}
                    fs = inner.get("feature_selection") or {}
                    ranked = fs.get("permutation_ranking") or []
                    names = [r.get("feature", "") for r in ranked[:3] if r.get("feature")]
                    return ", ".join(
                        n.replace("fund_", "").replace("_", " ").title() for n in names
                    ) if names else "—"

                display_df = recommendations.copy().sort_values("target_weight", ascending=False)
                if "payload" in display_df.columns:
                    display_df["key_signals"] = display_df["payload"].apply(
                        lambda p: _top_signals(p) if isinstance(p, dict) else "—"
                    )
                # Compute dollar allocation for display
                display_df["$ allocation"] = display_df["target_weight"] * capital

                def _exit_text(row, which: str) -> str:
                    if str(row.get("action")) not in ("Buy", "Short"):
                        return "—"
                    lv = risk_levels(row["ticker"], stop_mult, take_mult)
                    last = row.get("last_close")
                    if not last and isinstance(row.get("payload"), dict):
                        last = row["payload"].get("last_close")
                    stop_px, take_px = price_levels(float(last or 0), row["action"], lv)
                    pct = lv["stop_pct"] if which == "stop" else lv["take_pct"]
                    px = stop_px if which == "stop" else take_px
                    sign = "−" if which == "stop" else "+"
                    txt = f"{sign}{pct:.1%}"
                    if px:
                        txt += f" · ${px:,.2f}"
                    return txt + (" (est.)" if lv["estimated"] else "")

                display_df["stop"] = display_df.apply(lambda r: _exit_text(r, "stop"), axis=1)
                display_df["target"] = display_df.apply(lambda r: _exit_text(r, "take"), axis=1)
                display_df["typical_move"] = display_df["ticker"].map(
                    lambda t: risk_levels(t, stop_mult, take_mult)["typical_move"]
                )

                display_cols = ["ticker", "action", "target_weight", "$ allocation",
                                "confidence_score", "typical_move", "stop", "target",
                                "equity_strategy", "options_strategy", "key_signals"]
                display_df = display_df[[c for c in display_cols if c in display_df.columns]]

                st.dataframe(
                    display_df,
                    column_config={
                        "ticker": st.column_config.TextColumn("Ticker", width="small"),
                        "action": st.column_config.TextColumn("Action", width="small"),
                        "target_weight": st.column_config.ProgressColumn(
                            "Weight", format="%.1%", min_value=0, max_value=1
                        ),
                        "$ allocation": st.column_config.NumberColumn(
                            "$ Allocation", format="$%.0f"
                        ),
                        "confidence_score": st.column_config.ProgressColumn(
                            "Confidence", format="%.0%", min_value=0, max_value=1
                        ),
                        "typical_move": st.column_config.NumberColumn(
                            "Typical 5-day move", format="percent",
                            help="Standard deviation of the last 20 daily returns × √5.",
                        ),
                        "stop": st.column_config.TextColumn(
                            "Stop-loss", help="Loss from entry that closes the position, and the price it corresponds to from the last close.",
                        ),
                        "target": st.column_config.TextColumn(
                            "Take-profit", help="Gain from entry that closes the position, and the price it corresponds to from the last close.",
                        ),
                        "equity_strategy": st.column_config.TextColumn("Equity", width="medium"),
                        "options_strategy": st.column_config.TextColumn("Options", width="medium"),
                        "key_signals": st.column_config.TextColumn("Key Signals", width="large"),
                    },
                    width="stretch",
                    hide_index=True,
                )

            if "pair_trade" in recommendations.columns:
                pair_rows = recommendations[
                    recommendations["pair_trade"].astype(str).str.strip().astype(bool)
                ]
                if not pair_rows.empty:
                    st.markdown("---")
                    st.markdown("**Pair Trades & Coordination**")
                    for _, row in pair_rows.iterrows():
                        icon = "▲" if row.get("action") == "Buy" else "▼"
                        st.markdown(
                            f'<div style="padding:8px 14px;border-left:3px solid #6495ed;'
                            f'margin-bottom:6px;font-size:0.86em">'
                            f'<b>{icon} {row["ticker"]}</b> &nbsp;·&nbsp; {row["pair_trade"]}</div>',
                            unsafe_allow_html=True,
                        )

            if not trades.empty:
                with st.expander(f"Trade Log ({len(trades)} entries)"):
                    st.dataframe(trades, width="stretch", hide_index=True)

        # ── Risk X-Ray ────────────────────────────────────────────────────────
        if not recommendations.empty and (recommendations["target_weight"].abs() > 0).any():
            st.divider()
            st.markdown("**Risk X-Ray**")
            st.caption(
                "Historical simulation over the last year of daily prices for the positions above "
                "(shorts count as negative weight). Shows where the risk really comes from."
            )
            xray = insights.compute_risk_xray(recommendations, capital)
            if xray.get("error"):
                st.info(xray["error"])
            elif xray:
                x_cols = st.columns(4)
                x_cols[0].metric("Annual volatility", f"{xray['ann_vol']:.1%}")
                x_cols[1].metric(
                    "1-day VaR (95%)", f"${xray['var95_usd']:,.0f}",
                    help="On 1 day in 20, the portfolio lost at least this much over the past year.",
                )
                x_cols[2].metric(
                    "Expected shortfall", f"${xray['es95_usd']:,.0f}",
                    help="Average loss on those worst 1-in-20 days.",
                )
                x_cols[3].metric(
                    "Max drawdown", f"{xray['max_drawdown']:.1%}",
                    help=f"Peak {xray['dd_peak']} → trough {xray['dd_trough']}"
                    + (f", recovered {xray['dd_recovered']}" if xray["dd_recovered"] else ", not yet recovered"),
                )
                top = xray["risk_contrib"].iloc[0]
                if top["risk_share"] > 0.4 and len(xray["risk_contrib"]) > 1:
                    st.warning(
                        f"**{top['ticker']}** is {abs(top['weight']):.0%} of capital but "
                        f"**{top['risk_share']:.0%} of the risk**. Most of this portfolio's ups and downs come from one position."
                    )
                rx_left, rx_right = st.columns(2)
                with rx_left:
                    st.caption("Capital weight vs share of risk (red = risk well above its weight)")
                    st.plotly_chart(insights.build_risk_contribution_chart(xray["risk_contrib"]), width="stretch")
                with rx_right:
                    st.caption(f"Correlation of daily returns · average pair {xray['avg_corr']:.2f}")
                    st.plotly_chart(insights.build_correlation_heatmap(xray["corr"]), width="stretch")
                st.caption("Simulated drawdown of these weights")
                st.plotly_chart(insights.build_drawdown_area(xray["drawdown"]), width="stretch")

        # ── Paper Trader ──────────────────────────────────────────────────────
        st.divider()
        st.markdown("**Paper Trade this Portfolio**")
        st.caption(
            "Connects to your Alpaca paper account. Dry run logs orders locally "
            "without sending them to Alpaca. Turn off dry run to place real paper orders."
        )

        st.caption(
            f"Exits: each held stock closes at **{stop_mult:g}×** its typical 5-day move down "
            f"(stop-loss) or **{take_mult:g}×** up (take-profit), as listed in Position Details. "
            "Change the multipliers above the table. Stocks you already hold that aren't in this "
            "portfolio use the same rule with their own volatility."
        )

        from config import SETTINGS as _S

        _oc = _S.options
        opt_cols = st.columns([5, 2, 3])
        with opt_cols[1]:
            pt_option_budget = st.number_input(
                "Max $ per option trade", min_value=100, max_value=10_000,
                value=int(_oc.per_trade_budget), step=100, key="pt_option_budget",
            )
        with opt_cols[2]:
            st.caption("ATM 30-day calls on $100+ stocks often cost $500–$1,500 per contract.")
        pt_trade_options = opt_cols[0].toggle(
            "Also trade options (≈30-day at-the-money calls on Buy, puts on Short)",
            value=False,
            key="pt_trade_options",
            help=(
                f"Buys only, so the most any trade can lose is its premium. "
                f"Each trade is capped at your \"Max $ per option trade\" and {_oc.max_contracts} contracts; all option premium "
                f"capped at {_oc.max_total_premium_pct:.0%} of account equity; one option per stock; "
                f"skips spreads over {_oc.max_spread_pct:.0%}, open interest under {_oc.min_open_interest}, "
                f"and stocks with earnings within {_oc.earnings_blackout_days} days. Exits at "
                f"+{_oc.take_profit_pct:.0%} / −{_oc.stop_loss_pct:.0%} on premium, when the signal changes, "
                f"or with {_oc.close_at_dte} days left."
            ),
        )

        pt_ctrl_cols = st.columns([2, 2, 2, 4])
        with pt_ctrl_cols[0]:
            start_paper = st.button("▶ Start", width="stretch", key="pt_start")
        with pt_ctrl_cols[1]:
            stop_paper = st.button("■ Stop", width="stretch", key="pt_stop")
        with pt_ctrl_cols[2]:
            pt_dry_run = st.toggle("Dry run", value=True, key="pt_dry_run")
        pt_status_col = pt_ctrl_cols[3]

        if start_paper:
            if not selected_port_tickers:
                st.warning("Select at least one ticker to paper trade.")
            else:
                existing = st.session_state.get("portfolio_paper_trader")
                if existing is not None:
                    existing.stop()
                trader = AutoTrader(
                    tickers=selected_port_tickers,
                    capital=float(capital),
                    mode=port_mode,
                    paper=True,
                    stop_mult=float(stop_mult),
                    take_mult=float(take_mult),
                    trade_options=pt_trade_options,
                    option_budget=float(pt_option_budget),
                )
                trader.start(dry_run=pt_dry_run)
                st.session_state["portfolio_paper_trader"] = trader
                st.session_state["portfolio_paper_tickers"] = selected_port_tickers
                st.session_state["portfolio_paper_mode"] = port_mode
                st.session_state["portfolio_paper_dry_run"] = pt_dry_run

        if stop_paper:
            existing = st.session_state.get("portfolio_paper_trader")
            if existing is not None:
                existing.stop()
                st.session_state["portfolio_paper_trader"] = None
            st.info("Paper trader stopped.")

        # Status indicator
        pt = st.session_state.get("portfolio_paper_trader")
        pt_running = pt is not None and pt.is_running
        with pt_status_col:
            if pt_running:
                pt_tickers = st.session_state.get("portfolio_paper_tickers", [])
                pt_mode = st.session_state.get("portfolio_paper_mode", "")
                pt_order_mode = (
                    "dry run (no orders sent)"
                    if st.session_state.get("portfolio_paper_dry_run", True)
                    else "sending orders to Alpaca paper account"
                )
                st.success(
                    f"Paper trading active — {', '.join(pt_tickers)}  ·  {pt_mode} mode  ·  "
                    f"${capital:,.0f} capital  ·  {pt_order_mode}"
                    + ("  ·  stocks + options" if getattr(pt, "trade_options", False) else "  ·  stocks only")
                )
            elif pt is not None:
                st.info("Paper trader idle — thread has stopped.")
            else:
                st.caption("Paper trader not running.")

        # ── Live open positions from Alpaca ───────────────────────────────────
        if pt is not None:
            from trader.broker import get_broker_client as _gbk, get_open_positions as _gop
            _client = _gbk(paper=True)
            _positions = _gop(_client)
            if _positions:
                st.markdown("**Currently Open Positions (Alpaca Paper)**")
                _pos_df = pd.DataFrame(_positions)
                _pos_df["P&L"] = _pos_df["unrealized_pl"].apply(lambda v: f"${v:+,.2f}")
                _pos_df["Market Value"] = _pos_df["market_value"].apply(lambda v: f"${v:,.2f}")
                _pos_df["Avg Entry"] = _pos_df["avg_entry_price"].apply(lambda v: f"${v:,.2f}")
                st.dataframe(
                    _pos_df[["ticker", "side", "qty", "Avg Entry", "Market Value", "P&L"]],
                    width="stretch",
                    hide_index=True,
                )
            else:
                st.caption("No open positions in Alpaca paper account.")

    # ══════════════════════════════════════════════════════════════════════════
    # BACKTEST TAB
    # ══════════════════════════════════════════════════════════════════════════
    with backtest_tab:
        from models.backtest import run_portfolio_backtest

        st.markdown("### Portfolio Backtest vs S&P 500")
        st.caption(
            "Applies your trained models to historical feature data at each rebalance date, "
            "simulates portfolio selection, and compares cumulative returns against SPY. "
            "**Note:** models were trained on the full history, so this is an in-sample test — "
            "an optimistic upper bound, not a true out-of-sample forecast."
        )

        # ── Controls ──────────────────────────────────────────────────────────
        _available_bt_tickers = sorted(
            set(f.stem.split("_h")[0] for f in _MODEL_DIR.glob("*_h5.pkl"))
        )

        bt_col1, bt_col2, bt_col3, bt_col4 = st.columns([3, 1, 1, 1])
        with bt_col1:
            bt_tickers = st.multiselect(
                "Tickers to backtest",
                _available_bt_tickers,
                default=_available_bt_tickers,
                key="bt_tickers",
                label_visibility="collapsed",
                placeholder="Select tickers with trained models…",
            )
        with bt_col2:
            bt_period = st.selectbox("History", ["1y", "2y", "3y", "5y"], index=2, key="bt_period")
        with bt_col3:
            bt_horizon = st.selectbox("Horizon", [1, 5, 10], index=1, key="bt_horizon")
        with bt_col4:
            bt_rebal = st.selectbox("Rebalance", ["Weekly (5d)", "Biweekly (10d)", "Monthly (21d)"], index=2, key="bt_rebal")

        rebal_map = {"Weekly (5d)": 5, "Biweekly (10d)": 10, "Monthly (21d)": 21}
        bt_rebal_days = rebal_map[bt_rebal]

        bt_adv_left, bt_adv_right = st.columns([2, 8])
        with bt_adv_left:
            bt_conf = st.slider("Min confidence", 0.30, 0.80, 0.35, 0.05, key="bt_conf")
        with bt_adv_right:
            bt_shorts = st.toggle("Allow shorts", value=False, key="bt_shorts")

        run_bt = st.button("Run Backtest", type="primary", width="content", key="bt_run")

        if run_bt:
            if not bt_tickers:
                st.warning("Select at least one ticker that has a trained model.")
            else:
                progress_bar = st.progress(0.0)
                status_text = st.empty()

                def _bt_progress(pct: float, msg: str):
                    progress_bar.progress(min(pct, 1.0))
                    status_text.caption(msg)

                with st.spinner("Running backtest…"):
                    bt_result = run_portfolio_backtest(
                        bt_tickers,
                        period=bt_period,
                        horizon=bt_horizon,
                        rebalance_every=bt_rebal_days,
                        confidence_threshold=bt_conf,
                        capital=capital,
                        allow_shorts=bt_shorts,
                        progress_callback=_bt_progress,
                    )

                progress_bar.empty()
                status_text.empty()
                st.session_state["bt_result"] = bt_result

        # ── Results ───────────────────────────────────────────────────────────
        bt_result = st.session_state.get("bt_result")
        if bt_result:
            metrics = bt_result.get("metrics") or {}
            equity_curve = bt_result.get("equity_curve", None)
            spy_curve = bt_result.get("spy_curve", None)
            ticker_stats = bt_result.get("ticker_stats") or {}
            rebalance_log = bt_result.get("rebalance_log") or []
            recs = bt_result.get("recommendations") or []
            error = bt_result.get("error")

            if error:
                st.error(error)
            elif metrics:
                # ── Key metrics row ──────────────────────────────────────────
                st.markdown(format_metrics_row(metrics), unsafe_allow_html=True)

                if metrics.get("in_sample_warning"):
                    st.info(
                        "In-sample simulation: models were trained on this same data. "
                        "True out-of-sample performance will be lower. "
                        "Use this to understand signal quality and portfolio construction, "
                        "not as a forecast of future returns."
                    )

                # ── Equity curve + drawdown ──────────────────────────────────
                if equity_curve is not None and not equity_curve.empty:
                    if spy_curve is None or spy_curve.empty:
                        spy_curve = equity_curve.iloc[:0]
                    st.plotly_chart(
                        build_equity_chart(equity_curve, spy_curve, capital),
                        width="stretch",
                    )
                    st.plotly_chart(
                        build_drawdown_chart(equity_curve, spy_curve),
                        width="stretch",
                    )

                # ── Ticker accuracy + rolling returns ────────────────────────
                acc_col, roll_col = st.columns([4, 6])
                with acc_col:
                    if ticker_stats:
                        st.plotly_chart(
                            build_ticker_accuracy_chart(ticker_stats),
                            width="stretch",
                        )
                with roll_col:
                    if rebalance_log:
                        st.plotly_chart(
                            build_rolling_returns_chart(rebalance_log),
                            width="stretch",
                        )

                # ── Recommendations ──────────────────────────────────────────
                st.divider()
                st.markdown("### Model Improvement Recommendations")
                for i, rec in enumerate(recs, 1):
                    st.markdown(
                        f'<div style="padding:10px 16px;margin-bottom:8px;'
                        f'border-left:3px solid #6495ed;'
                        f'font-size:0.92em;line-height:1.6">'
                        f'<b>{i}.</b> {rec}</div>',
                        unsafe_allow_html=True,
                    )

                # ── Rebalance log detail ─────────────────────────────────────
                if rebalance_log:
                    with st.expander(f"Rebalance Log ({len(rebalance_log)} periods)"):
                        log_df = pd.DataFrame([
                            {
                                "Date": r["date"],
                                "Positions": r["positions"],
                                "Portfolio %": r["port_ret"],
                                "SPY %": r["spy_ret"],
                                "vs SPY": round(r["port_ret"] - r["spy_ret"], 3),
                            }
                            for r in rebalance_log
                        ])
                        st.download_button(
                            "Download rebalance log (CSV)",
                            log_df.to_csv(index=False),
                            file_name="backtest_rebalance_log.csv",
                            mime="text/csv",
                            icon=":material/download:",
                            key="bt_csv",
                        )
                        st.dataframe(
                            log_df,
                            column_config={
                                "Portfolio %": st.column_config.NumberColumn(format="%.2f%%"),
                                "SPY %": st.column_config.NumberColumn(format="%.2f%%"),
                                "vs SPY": st.column_config.NumberColumn(format="%.2f%%"),
                            },
                            width="stretch",
                            hide_index=True,
                        )
        else:
            st.info("Configure the settings above and click **Run Backtest** to start.")

    # ══════════════════════════════════════════════════════════════════════════
    # CHEAPER PEERS TAB
    # ══════════════════════════════════════════════════════════════════════════
    with peers_tab:
        _render_peers_tab()


def _alert_job_status() -> str:
    import os
    import subprocess

    try:
        res = subprocess.run(
            ["launchctl", "print", f"gui/{os.getuid()}/com.stockpredictor.alerts"],
            capture_output=True, text=True, timeout=5,
        )
        return "running" if res.returncode == 0 else "not installed"
    except Exception:
        return "unknown"


def _render_alerts_tab() -> None:
    from alerts import notify, store
    from alerts.run import run as run_alert_pass, send_test_email

    st.markdown("### Email alerts")
    configured = notify.is_configured()
    job = _alert_job_status()

    s1, s2, s3 = st.columns(3)
    with s1:
        with st.container(border=True):
            st.markdown("**Email**")
            if configured:
                st.markdown(f":green[:material/check_circle: Set up] → {notify.email_config()['to']}")
            else:
                st.markdown(":orange[:material/warning: Not set up yet]")
    with s2:
        with st.container(border=True):
            st.markdown("**Background job**")
            if job == "running":
                st.markdown(":green[:material/check_circle: Running every 15 min]")
            else:
                st.markdown(f":orange[:material/schedule: {job.capitalize()}]")
    with s3:
        with st.container(border=True):
            st.markdown("**Last alert**")
            hist = store.recent_alerts(limit=1)
            st.markdown(hist["sent_at"].iloc[0][:16].replace("T", " ") + " UTC" if not hist.empty else "None yet")

    with st.expander("Setup steps", expanded=not configured or job != "running", icon=":material/settings:"):
        st.markdown(
            "1. **Create a Gmail app password.** In your Google Account go to *Security → 2-Step Verification* "
            "(turn it on if it's off), then *App passwords*. Create one named \"Stock Predictor\" and copy the "
            "16-character code.\n"
            "2. **Add these lines to the `.env` file** in the project folder (it's gitignored, so it never gets pushed):"
        )
        st.code(
            "ALERT_EMAIL_TO=you@example.com\nALERT_SMTP_USER=you@gmail.com\nALERT_SMTP_PASSWORD=abcd efgh ijkl mnop",
            language="bash",
        )
        st.markdown(
            "3. **Restart the app**, then click **Send test email** below.\n"
            "4. **Turn on background checks** in a terminal:"
        )
        st.code('cd "/Users/jakobmccleary/Desktop/Stock Predictor"\nscripts/alerts_launchd.sh install', language="bash")
        st.caption(
            "For a phone notification, turn on notifications for this sender in your mail app. Some carriers "
            "also offer an email-to-text address you can add to ALERT_EMAIL_TO (comma-separated), but they're "
            "unreliable and AT&T has shut its down."
        )

    b1, b2, b3, _ = st.columns([1.3, 1.3, 1.6, 3])
    with b1:
        if st.button("Send test email", icon=":material/send:", width="stretch", disabled=not configured):
            ok, msg = send_test_email()
            (st.success if ok else st.error)(msg)
    with b2:
        if st.button("Preview alerts", icon=":material/visibility:", width="stretch",
                     help="Run the checks now and show what would be sent, without sending or recording anything."):
            with st.spinner("Checking…"):
                res = run_alert_pass(dry_run=True)
            st.session_state["alert_preview"] = res["message"]
    with b3:
        if st.button("Check and send now", icon=":material/notifications_active:", width="stretch",
                     disabled=not configured):
            with st.spinner("Checking…"):
                res = run_alert_pass()
            (st.success if res["sent"] or res["new"] == 0 else st.error)(res["message"])
    if st.session_state.get("alert_preview"):
        st.code(st.session_state["alert_preview"], language=None)

    st.divider()
    left, right = st.columns([2, 3])
    with left:
        st.markdown("**What to send**")
        settings = store.get_settings()
        labels = {
            "price_rules": "Price & moving-average rules (market hours)",
            "model_changes": "Model call changes (up ↔ down)",
            "portfolio_trades": "Portfolio changes & paper trades",
            "daily_summary": "Daily summary after the close",
            "refresh_after_close": "Refresh all data after the close before the summary",
        }
        for key, label in labels.items():
            val = st.toggle(label, value=bool(settings.get(key)), key=f"alert_set_{key}")
            if val != bool(settings.get(key)):
                store.set_setting(key, val)

    with right:
        st.markdown("**Price rules**")
        with st.form("add_alert_rule", clear_on_submit=True):
            r1, r2, r3 = st.columns([1.2, 1.6, 1.2])
            with r1:
                rule_ticker = st.text_input("Ticker", placeholder="NVDA")
            with r2:
                rule_kind = st.selectbox("When", ["Goes above", "Goes below", "Crosses moving average"])
            with r3:
                if rule_kind == "Crosses moving average":
                    rule_value = st.selectbox("Days", [20, 50, 200], index=1)
                else:
                    rule_value = st.number_input("Price ($)", min_value=0.01, value=100.0, step=1.0)
            rule_note = st.text_input("Note (optional)", placeholder="e.g. consider calls on a breakout")
            if st.form_submit_button("Add rule", icon=":material/add_alert:"):
                if not rule_ticker.strip():
                    st.warning("Enter a ticker.")
                else:
                    kind = {"Goes above": "price_above", "Goes below": "price_below"}.get(rule_kind, "ma_cross")
                    store.add_rule(rule_ticker, kind, float(rule_value), rule_note)
                    st.success(f"Added {rule_ticker.upper()} rule.")

        rules = store.list_rules()
        if rules.empty:
            st.caption("No rules yet. Price rules fire once and then switch off; moving-average rules stay on.")
        else:
            view = rules.copy()
            view["rule"] = view.apply(
                lambda r: f"{r.ticker} above ${r.value:,.2f}" if r.kind == "price_above"
                else f"{r.ticker} below ${r.value:,.2f}" if r.kind == "price_below"
                else f"{r.ticker} crosses {int(r.value)}-day average", axis=1,
            )
            view["status"] = view.apply(
                lambda r: "Active" if r.active else f"Triggered {str(r.triggered_at or '')[:10]}", axis=1,
            )
            st.dataframe(view[["id", "rule", "status", "note"]], hide_index=True,
                         column_config={"id": st.column_config.NumberColumn("ID", width="small")})
            m1, m2, m3 = st.columns([1.2, 1, 1])
            with m1:
                pick = st.selectbox("Rule", view["id"].tolist(), format_func=lambda i: view.set_index("id").loc[i, "rule"],
                                    label_visibility="collapsed", key="alert_rule_pick")
            with m2:
                if st.button("Re-arm", icon=":material/restart_alt:", width="stretch"):
                    store.set_rule_active(int(pick), True)
                    st.rerun()
            with m3:
                if st.button("Delete", icon=":material/delete:", width="stretch"):
                    store.delete_rule(int(pick))
                    st.rerun()

    st.divider()
    st.markdown("**Recent alerts**")
    hist = store.recent_alerts(limit=50)
    if hist.empty:
        st.caption("Nothing sent yet.")
    else:
        st.dataframe(
            hist,
            column_config={
                "sent_at": st.column_config.TextColumn("When (UTC)"),
                "category": st.column_config.TextColumn("Type", width="small"),
                "subject": st.column_config.TextColumn("Alert", width="large"),
                "delivered": st.column_config.CheckboxColumn("Emailed"),
            },
            hide_index=True,
        )


@st.cache_data(ttl=300, show_spinner=False)
def _cached_market_overview() -> pd.DataFrame:
    return insights.load_market_overview()


def _render_overview_tab() -> None:
    overview = _cached_market_overview()
    if overview.empty:
        st.info("No tracked tickers yet. Add tickers above and click Run Pipeline.")
        return
    as_of = overview["as_of"].max()
    top_l, top_r = st.columns([3, 2])
    with top_l:
        st.markdown("### Market overview")
        st.caption(
            f"Your {len(overview)} tracked tickers, grouped by industry and sized by market cap. "
            f"Prices as of the {as_of} close. Hover a tile for the model's latest call."
        )
    with top_r:
        color_by = st.segmented_control(
            "Color by",
            ["1D", "5D", "1M", "Model 5D"],
            default="1D",
            key="heatmap_color",
        ) or "1D"
    field = {"1D": "chg_1d", "5D": "chg_5d", "1M": "chg_1m", "Model 5D": "model_move_5d"}[color_by]

    k = st.columns(4)
    up = int((overview["chg_1d"] > 0).sum())
    k[0].metric("Up / down today", f"{up} / {len(overview) - up}")
    k[1].metric("Median 1D move", f"{overview['chg_1d'].median():+.2%}")
    best = overview.loc[overview["chg_1d"].idxmax()]
    worst = overview.loc[overview["chg_1d"].idxmin()]
    k[2].metric("Best", best["ticker"], f"{best['chg_1d']:+.2%}")
    k[3].metric("Worst", worst["ticker"], f"{worst['chg_1d']:+.2%}")

    st.plotly_chart(insights.build_market_heatmap(overview, field), width="stretch")

    with st.expander("Table view"):
        st.dataframe(
            overview.sort_values(field, ascending=False),
            column_config={
                "ticker": st.column_config.TextColumn("Ticker", width="small"),
                "industry": st.column_config.TextColumn("Industry"),
                "market_cap": st.column_config.NumberColumn("Mkt cap", format="compact"),
                "price": st.column_config.NumberColumn("Price", format="$%.2f"),
                "as_of": st.column_config.TextColumn("Close of"),
                "chg_1d": st.column_config.NumberColumn("1D", format="percent"),
                "chg_5d": st.column_config.NumberColumn("5D", format="percent"),
                "chg_1m": st.column_config.NumberColumn("1M", format="percent"),
                "model_dir": st.column_config.TextColumn("Model call"),
                "model_conf": st.column_config.ProgressColumn("Confidence", min_value=0, max_value=1, format="percent"),
                "model_move_5d": st.column_config.NumberColumn("Model 5D", format="percent"),
            },
            hide_index=True,
        )


def _render_call_payoff(results: pd.DataFrame) -> None:
    """Breakeven / expected-move check for buying the ~30D ATM call on one peer."""
    priced = results.dropna(subset=["atm_call_cost", "atm_strike", "price"])
    priced = priced[priced["atm_call_cost"] > 0]
    if priced.empty:
        return
    with st.container(border=True):
        st.markdown("**Call payoff check**")
        pick = st.selectbox(
            "Peer to analyze",
            priced["ticker"].tolist(),
            key="payoff_pick",
            label_visibility="collapsed",
        )
        row = priced.set_index("ticker").loc[pick]
        dte = int(row.get("dte") or 30)
        a = insights.long_call_analysis(
            float(row["price"]), float(row["atm_strike"]), float(row["atm_call_cost"]), float(row.get("iv") or 0), dte
        )
        c = st.columns(4)
        c[0].metric("Max loss", f"${a['max_loss']:,.0f}", help="The premium paid for one contract")
        c[1].metric("Breakeven", f"${a['breakeven']:,.2f}", f"{a['required_move']:+.1%} needed", delta_color="off")
        c[2].metric(
            "Expected ±1σ move", f"{a['one_sigma_move']:.1%}" if a["one_sigma_move"] == a["one_sigma_move"] else "—",
            help=f"What the option's implied volatility prices in over {dte} days",
        )
        c[3].metric(
            "Chance above breakeven",
            f"{a['prob_above_breakeven']:.0%}" if a["prob_above_breakeven"] == a["prob_above_breakeven"] else "—",
            help="Lognormal estimate from implied volatility. Not the model's prediction.",
        )
        st.plotly_chart(
            insights.build_call_payoff_chart(
                float(row["price"]), float(row["atm_strike"]), float(row["atm_call_cost"]), float(row.get("iv") or 0), dte
            ),
            width="stretch",
        )
        st.caption(
            f"{pick} ${row['atm_strike']:,.2f} call expiring {row.get('expiry', '')} ({dte} days). "
            "If the required move is bigger than the expected move, the stock has to beat what the market already prices in."
        )


@st.cache_data(ttl=900, show_spinner=False)
def _cached_peer_search(ticker: str, max_price: float, min_oi: int, max_spread: float, smaller_cap: bool) -> dict:
    from data.peer_finder import find_cheaper_peers

    return find_cheaper_peers(
        ticker,
        max_price=max_price,
        min_open_interest=min_oi,
        max_spread_pct=max_spread,
        require_smaller_cap=smaller_cap,
    )


def _run_peer_predictions(tickers: list[str]) -> None:
    """Fresh predictions (training missing models) without touching the saved portfolio."""
    from config import MODEL_DIR
    from pipeline import run_predictions_only

    tickers = list(dict.fromkeys(t.upper() for t in tickers if t))
    new = [t for t in tickers if not (MODEL_DIR / f"{t}_h5.pkl").exists()]
    label = f"Running the model on {len(tickers)} tickers"
    if new:
        label += f" and training new models for {len(new)} ({', '.join(new)}), about {30 * len(new) // 60 + 1} min"
    with st.spinner(label + "…"):
        try:
            st.session_state["peer_predictions"] = run_predictions_only(tickers)
        except Exception as exc:
            st.session_state["peer_predictions"] = {"predictions": {}, "auto_trained": [], "errors": {"all": str(exc)}}


def _render_peers_tab() -> None:
    st.markdown("### Cheaper peers for options")
    st.caption(
        "Finds stocks in the same industry (or sector) that are smaller and cheaper per share, "
        "have liquid listed options, and are showing technical strength. Contract cost depends on "
        "share price and implied volatility, so both are shown. Market data is live from Yahoo Finance "
        "and Finnhub; results are cached for 15 minutes."
    )
    with st.form("peer_search"):
        f1, f2, f3, f4 = st.columns([2, 1.3, 1.3, 1.3])
        with f1:
            peer_source = st.text_input("Find peers of", value="NVDA").strip().upper()
        with f2:
            peer_max_price = st.number_input("Max share price ($)", 5.0, 500.0, 60.0, 5.0)
        with f3:
            peer_min_oi = st.number_input("Min ATM open interest", 0, 10_000, 100, 50)
        with f4:
            peer_max_spread = st.slider("Max bid/ask spread", 0.05, 0.40, 0.15, 0.05, format="%.2f")
        t1, t2 = st.columns(2)
        with t1:
            peer_smaller = st.toggle("Only smaller market cap than the source", value=True)
        with t2:
            peer_predict = st.toggle(
                "Run fresh model predictions for the peers",
                value=True,
                help="Refreshes prices and runs the 1/5/10-day models for every peer that passes. "
                "Peers without a model get one trained first (about 30 seconds each). "
                "Your saved portfolio is not changed.",
            )
        peer_go = st.form_submit_button("Find peers", type="primary")

    if peer_go and peer_source:
        with st.spinner(f"Screening the {peer_source} industry and checking option chains…"):
            st.session_state["peer_result"] = _cached_peer_search(
                peer_source, float(peer_max_price), int(peer_min_oi), float(peer_max_spread), bool(peer_smaller)
            )
            st.session_state["peer_result_source"] = peer_source
            st.session_state.pop("peer_predictions", None)
        _res = st.session_state["peer_result"]
        if peer_predict and not _res.get("error") and not _res["results"].empty:
            _run_peer_predictions([peer_source] + _res["results"]["ticker"].tolist())

    res = st.session_state.get("peer_result")
    if not res:
        st.info("Enter a ticker and click **Find peers**.")
        return
    if res.get("error"):
        st.error(res["error"])
        return

    src = res.get("source") or {}
    space = res.get("space") or {}
    src_name = st.session_state.get("peer_result_source", "")
    if src:
        m = st.columns(4)
        m[0].metric(f"{src_name} price", f"${src.get('price', 0):,.2f}")
        m[1].metric("Market cap", f"${src.get('market_cap', 0) / 1e9:,.1f}B")
        m[2].metric("Strength score", f"{src.get('strength_score', 0):.0f}/100")
        _cost = src.get("atm_call_cost")
        m[3].metric("~30D ATM call", f"${_cost:,.0f}" if _cost else "—", help="Cost of one at-the-money call contract")
    st.caption(
        f"Industry: {space.get('industry') or '—'}  ·  Sector: {space.get('sector') or '—'}  ·  "
        f"{len(res.get('candidates', []))} candidates screened"
    )

    results = res["results"]
    if results.empty:
        st.warning("No peers passed every filter. Try a higher max price, lower open interest or wider spread.")
    else:
        preds = st.session_state.get("peer_predictions") or {}
        pred_map = preds.get("predictions") or {}
        if not pred_map:
            if st.button("Run model predictions for these peers", icon=":material/model_training:", key="peer_predict_btn"):
                _run_peer_predictions([src_name] + results["ticker"].tolist())
                preds = st.session_state.get("peer_predictions") or {}
                pred_map = preds.get("predictions") or {}
        else:
            _src_pred = pred_map.get(src_name)
            _msg = f"Fresh model predictions for {len(pred_map)} tickers"
            if preds.get("auto_trained"):
                _msg += f"; trained new models for {', '.join(preds['auto_trained'])}"
            if _src_pred and _src_pred.get("pred_return_5d") is not None:
                _msg += f". {src_name} itself: {_src_pred['pred_return_5d']:+.1%} over 5 days"
            st.caption(_msg + ".")
            if preds.get("errors"):
                st.warning("No prediction for: " + ", ".join(f"{k} ({v[:60]})" for k, v in preds["errors"].items()))

        def _call(tk: str) -> str:
            p = pred_map.get(tk)
            if not p or p.get("pred_return_5d") is None:
                return "—"
            if p.get("out_of_range"):
                return "Unreliable"
            return "Up" if p["pred_return_5d"] > 0 else "Down"

        view = results.copy()
        view["market_cap_b"] = view["market_cap"] / 1e9
        view["model_call"] = view["ticker"].map(_call)
        view["pred_5d"] = view["ticker"].map(
            lambda t: None if _call(t) in ("—", "Unreliable") else pred_map[t]["pred_return_5d"]
        )
        view["model_conf"] = view["ticker"].map(
            lambda t: None if _call(t) in ("—", "Unreliable") else pred_map[t].get("confidence")
        )
        cols = ["ticker", "price", "market_cap_b", "strength_score", "model_call", "pred_5d", "model_conf",
                "atm_call_cost", "iv", "open_interest", "spread_pct", "expiry", "rs_1m", "rs_3m", "rsi14"]
        st.dataframe(
            view[[c for c in cols if c in view.columns]],
            column_config={
                "ticker": st.column_config.TextColumn("Ticker", width="small"),
                "price": st.column_config.NumberColumn("Price", format="$%.2f"),
                "market_cap_b": st.column_config.NumberColumn("Mkt cap", format="$%.1fB"),
                "strength_score": st.column_config.ProgressColumn(
                    "Strength", min_value=0, max_value=100, format="%.0f",
                    help="Trend vs 50-day average, 1M/3M strength vs SPY, RSI health",
                ),
                "atm_call_cost": st.column_config.NumberColumn(
                    "ATM call / contract", format="$%.0f", help="Mid price × 100 for the ~30-day at-the-money call"
                ),
                "iv": st.column_config.NumberColumn("IV", format="percent"),
                "open_interest": st.column_config.NumberColumn("ATM OI", format="%d"),
                "spread_pct": st.column_config.NumberColumn("Spread", format="percent"),
                "expiry": st.column_config.TextColumn("Expiry"),
                "rs_1m": st.column_config.NumberColumn("vs SPY 1M", format="percent"),
                "rs_3m": st.column_config.NumberColumn("vs SPY 3M", format="percent"),
                "rsi14": st.column_config.NumberColumn("RSI", format="%.0f"),
                "model_call": st.column_config.TextColumn(
                    "Model 5D call",
                    help="This app's model, run fresh. 'Unreliable' = the prediction is far outside "
                    "what the model was trained on (usually a brand-new model on a volatile stock).",
                ),
                "pred_5d": st.column_config.NumberColumn("Model 5D move", format="percent"),
                "model_conf": st.column_config.ProgressColumn(
                    "Confidence", min_value=0, max_value=1, format="percent",
                    help="Calibrated: how often past predictions this strong were right (≈47–55%).",
                ),
            },
            hide_index=True,
        )
        st.download_button(
            "Download results (CSV)",
            results.to_csv(index=False),
            file_name=f"{src_name}_cheaper_peers.csv",
            mime="text/csv",
            icon=":material/download:",
            key="peers_csv",
        )
        _render_call_payoff(results)
        st.caption(
            "Strength ≥ 60 is a solid uptrend with relative strength; under 40 means the stock is lagging. "
            "A low score is information too: it means nothing in this space is set up well right now. "
            "Model calls come from models trained on each stock's own history; new ones have no track "
            "record yet, so check the Stock tab's walk-forward accuracy before relying on them."
        )

    rejected = res.get("rejected")
    if rejected is not None and not rejected.empty:
        with st.expander(f"Filtered out ({len(rejected)})"):
            st.dataframe(
                rejected[["ticker", "price", "strength_score", "rejected_because"]],
                column_config={
                    "price": st.column_config.NumberColumn("Price", format="$%.2f"),
                    "strength_score": st.column_config.NumberColumn("Strength", format="%.0f"),
                    "rejected_because": st.column_config.TextColumn("Why", width="large"),
                },
                hide_index=True,
            )


if __name__ == "__main__":
    render_app()
