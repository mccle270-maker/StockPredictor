"""Main Streamlit UI for the refactored layered stock predictor."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from models.infer import load_latest_inference_results
from pipeline import run_pipeline
from trader.auto_trader import AutoTrader
from ui.portfolio_tab import load_portfolio_view
from ui.stock_tab import list_available_tickers, load_stock_view


def render_app() -> None:
    st.set_page_config(page_title="Stock Predictor", layout="wide")
    st.title("Stock Predictor")
    st.caption("Run the pipeline once. The UI reads stored results only.")

    if "auto_trader" not in st.session_state:
        st.session_state["auto_trader"] = None

    with st.sidebar:
        tickers_raw = st.text_input("Tickers", value="AAPL,MSFT,NVDA")
        capital = st.number_input("Capital", min_value=1000.0, value=10000.0, step=1000.0)
        mode = st.selectbox("Portfolio Mode", ["Conservative", "Risky", "Model-Driven"], index=0)
        period = st.selectbox("Data Period", ["6mo", "1y", "2y", "3y", "5y"], index=1)
        horizon = st.selectbox("Prediction Horizon", [1, 5, 10], index=1)
        model_type = st.selectbox("Model Type", ["xgb", "rf", "gbrt", "linreg"], index=0)

        run_clicked = st.button("Run", type="primary", use_container_width=True)

        start_auto = st.button("Start Auto-Trader", use_container_width=True)
        stop_auto = st.button("Stop Auto-Trader", use_container_width=True)

    tickers = [token.strip().upper() for token in tickers_raw.split(",") if token.strip()]

    if run_clicked:
        with st.spinner("Running pipeline..."):
            try:
                result = run_pipeline(
                    tickers,
                    capital=capital,
                    mode=mode,
                    period=period,
                    model_type=model_type,
                    horizon=int(horizon),
                )
                st.session_state["last_run_id"] = result["run_id"]
                st.success(f"Pipeline completed for {len(result['tickers'])} ticker(s).")
            except Exception as exc:
                st.error(str(exc))

    if start_auto:
        trader = AutoTrader(tickers=tickers, capital=float(capital), mode=mode)
        trader.start(dry_run=True)
        st.session_state["auto_trader"] = trader
        st.info("Auto-trader started in dry-run mode.")

    if stop_auto:
        trader = st.session_state.get("auto_trader")
        if trader is not None:
            trader.stop()
            st.session_state["auto_trader"] = None
        st.info("Auto-trader stop requested.")

    stock_tab, portfolio_tab = st.tabs(["Stock", "Portfolio"])

    with stock_tab:
        available_tickers = list_available_tickers()
        if not available_tickers:
            st.info("No stored inference results yet. Train models, then run the pipeline.")
        else:
            selected = st.selectbox("Ticker", available_tickers)
            stock_view = load_stock_view(selected)
            inference = stock_view["latest_inference"]
            prices = stock_view["prices"]
            raw = stock_view["raw_prediction"]
            strategy = stock_view.get("strategy", {})
            strategy_scorecard = stock_view.get("strategy_scorecard", {})

            metric_cols = st.columns(5)
            metric_cols[0].metric("Current Price", f"{float(inference.get('last_close') or 0.0):.2f}")
            metric_cols[1].metric("Direction", str(inference.get("predicted_direction") or "—").upper())
            metric_cols[2].metric("Price Target", f"{float(inference.get('predicted_price_target') or 0.0):.2f}")
            metric_cols[3].metric("Confidence", f"{float(inference.get('confidence_score') or 0.0):.0%}")
            metric_cols[4].metric("Accuracy", f"{float(inference.get('accuracy_score') or 0.0):.0%}")

            if not prices.empty and "Close" in prices.columns:
                chart = go.Figure()
                chart.add_trace(go.Scatter(x=prices.index, y=prices["Close"], mode="lines", name="Close"))
                chart.update_layout(height=320, margin=dict(l=20, r=20, t=20, b=20))
                st.plotly_chart(chart, use_container_width=True)

            indicator_cols = st.columns(4)
            indicator_cols[0].metric("RSI", f"{float(raw.get('rsi14') or 0.0):.1f}")
            indicator_cols[1].metric("MACD", f"{float(raw.get('macd') or 0.0):.3f}")
            indicator_cols[2].metric("20D Vol", f"{float(raw.get('vol_20d') or 0.0):.1%}")
            indicator_cols[3].metric("P(Up)", f"{float(raw.get('prob_up') or 0.0):.0%}")

            st.subheader("Headline Risk")
            headlines = stock_view["headlines"]
            if headlines.empty:
                st.write("No stored headlines.")
            else:
                display = headlines[["published_at", "headline", "risk_score", "direction"]].copy()
                st.dataframe(display, use_container_width=True, hide_index=True)

            st.subheader("Tip")
            st.write(stock_view["tips"])

            if strategy:
                st.subheader("Trade Setup")
                strategy_cols = st.columns(4)
                strategy_cols[0].metric("Equity", str(strategy.get("equity_strategy") or "—"))
                strategy_cols[1].metric("Options", str(strategy.get("options_strategy") or "—"))
                strategy_cols[2].metric("Hedge", str(strategy.get("hedge_strategy") or "—"))
                strategy_cols[3].metric("Bucket", str(strategy.get("strategy_bucket") or "—").replace("_", " ").title())
                st.caption(str(strategy.get("strategy_summary") or ""))

            if strategy_scorecard:
                st.subheader("Structure Scorecard")
                score_cols = st.columns(4)
                score_cols[0].metric("Recommended Structure", str(strategy_scorecard.get("recommended_structure") or "—"))
                score_cols[1].metric("Recent Hit Rate", f"{float(strategy_scorecard.get('recent_hit_rate') or 0.0):.0%}")
                score_cols[2].metric("Recent Avg Return", f"{float(strategy_scorecard.get('recent_avg_return') or 0.0):.1%}")
                score_cols[3].metric("Mode", str(strategy_scorecard.get("portfolio_mode") or "—"))
                st.caption(str(strategy_scorecard.get("rationale") or ""))

            feature_selection = raw.get("feature_selection", {}) if isinstance(raw, dict) else {}
            if feature_selection:
                st.subheader("Model Edge")
                edge_rows = feature_selection.get("permutation_ranking", [])[:5]
                family_summary = feature_selection.get("feature_family_summary", {})
                edge_cols = st.columns(3)
                edge_cols[0].metric("Asset Type", str(raw.get("asset_type") or "unknown").upper())
                edge_cols[1].metric("Approved Features", str(raw.get("approved_feature_count") or len(feature_selection.get("approved_features", []))))
                edge_cols[2].metric("Top Feature Family", str(family_summary.get("top_family") or "—").replace("_", " ").title())

                if edge_rows:
                    edge_display = pd.DataFrame(
                        [
                            {
                                "feature": row.get("feature"),
                                "edge_score": float(row.get("edge_score") or 0.0),
                                "gain": float(row.get("gain") or 0.0),
                                "accuracy_drop": float(row.get("accuracy_drop") or 0.0),
                            }
                            for row in edge_rows
                        ]
                    )
                    st.dataframe(edge_display, use_container_width=True, hide_index=True)

                family_rows = family_summary.get("families", [])[:5]
                if family_rows:
                    family_display = pd.DataFrame(
                        [
                            {
                                "family": str(row.get("family", "")).replace("_", " ").title(),
                                "approved_count": int(row.get("approved_count") or 0),
                                "avg_edge_score": float(row.get("avg_edge_score") or 0.0),
                                "avg_gain": float(row.get("avg_gain") or 0.0),
                            }
                            for row in family_rows
                        ]
                    )
                    st.dataframe(family_display, use_container_width=True, hide_index=True)

            st.subheader("Data Quality")
            quality = stock_view["data_quality"]
            layer1 = quality.get("layer1", {})
            layer2 = quality.get("layer2_features", {})
            quality_cols = st.columns(4)
            quality_cols[0].metric("Layer1 Completeness", f"{float(layer1.get('completeness_score') or 0.0):.0%}")
            quality_cols[1].metric("Layer2 Completeness", f"{float(layer2.get('completeness_score') or 0.0):.0%}")
            quality_cols[2].metric("Price Rows", str(layer1.get("metrics", {}).get("price_rows", 0)))
            quality_cols[3].metric("Feature Columns", str(layer2.get("metrics", {}).get("feature_columns", 0)))

            source_summary = layer1.get("source_summary", {})
            if source_summary:
                st.caption(
                    f"Sources: prices={source_summary.get('price_source', 'unknown')}, "
                    f"fundamentals={', '.join(source_summary.get('fundamental_sources', [])) or 'none'}, "
                    f"headlines={', '.join(source_summary.get('headline_sources', [])) or 'none'}"
                )

    with portfolio_tab:
        portfolio_view = load_portfolio_view(limit=100)
        recommendations = portfolio_view["recommendations"]
        trades = portfolio_view["trade_log"]
        inference_df = load_latest_inference_results()

        if not inference_df.empty:
            summary_cols = st.columns(4)
            summary_cols[0].metric("Tickers", len(inference_df))
            summary_cols[1].metric("Avg Confidence", f"{pd.to_numeric(inference_df['confidence_score'], errors='coerce').fillna(0).mean():.0%}")
            summary_cols[2].metric("Bullish", int((inference_df["predicted_direction"] == "up").sum()))
            summary_cols[3].metric("Bearish", int((inference_df["predicted_direction"] == "down").sum()))

        st.subheader("Portfolio Recommendations")
        if recommendations.empty:
            st.write("No stored portfolio recommendations.")
        else:
            display = recommendations[["ticker", "portfolio_mode", "action", "target_weight", "confidence_score", "rationale"]].copy()
            if "payload" in recommendations.columns:
                payload_df = pd.json_normalize(recommendations["payload"])
                for column in ["equity_strategy", "options_strategy", "hedge_strategy", "pair_trade"]:
                    if column in payload_df.columns:
                        display[column] = payload_df[column]
            st.dataframe(display, use_container_width=True, hide_index=True)

        st.subheader("Trade Log")
        if trades.empty:
            st.write("No trade log entries.")
        else:
            st.dataframe(trades, use_container_width=True, hide_index=True)


if __name__ == "__main__":
    render_app()
