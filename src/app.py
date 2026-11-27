"""
Interactive Streamlit Quantitative Dashboard: Demand-Side COMEX Copper (HG=F).
Evaluates macro liquidity, cross-asset relative value, institutional positioning,
and walk-forward out-of-sample forecasting performance.
"""

from datetime import datetime, timedelta
from pathlib import Path
import pickle
import subprocess
import sys
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import polars as pl
import streamlit as st

# Setup Root Path
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.append(str(REPO_ROOT))

from config.settings import FEATURES_PARQUET, MODELS_DIR
from src.models.backtest import run_historical_backtest

st.set_page_config(
    page_title="Demand-Side Copper Quant Pipeline",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data(ttl=300)
def load_data():
    """Loads engineered feature table and returns as Polars DataFrame."""
    return pl.read_parquet(FEATURES_PARQUET).sort("date")


def load_model(filename: str):
    """Loads serialized LightGBM booster artifact."""
    path = MODELS_DIR / filename
    if not path.exists():
        return None, None
    with open(path, "rb") as f:
        artifact = pickle.load(f)
    return artifact["booster"], artifact["features"]


def run_pipeline_update():
    """Executes main.py to rebuild features and refresh dataset."""
    try:
        res = subprocess.run(
            [sys.executable, str(REPO_ROOT / "main.py"), "--skip-ingestion"],
            capture_output=True,
            text=True,
            check=True,
        )
        return True, res.stdout
    except subprocess.CalledProcessError as e:
        return False, e.stderr


# --- Sidebar Controls (Model & Regime Parameters Only) ---
st.sidebar.title("⚡ Copper Demand Model")
st.sidebar.caption("COMEX Copper (HG=F) Quantitative Pipeline")

if st.sidebar.button("🔄 Recalculate Demand Features"):
    with st.spinner("Re-aligning feeds and computing demand features..."):
        success, log = run_pipeline_update()
        if success:
            st.sidebar.success("Pipeline refreshed successfully!")
            st.cache_data.clear()
        else:
            st.sidebar.error(f"Refresh failed: {log[:200]}")

st.sidebar.markdown("---")
st.sidebar.subheader("Signal & Regime Parameters")
conviction_pct = st.sidebar.slider(
    "Min Conviction Threshold (%)",
    min_value=52,
    max_value=70,
    value=56,
    step=1,
    help="Minimum blended bullish/bearish probability required to trigger a directional signal.",
)
use_trend_filter = st.sidebar.checkbox(
    "Enforce 50-Day SMA Regime Filter",
    value=True,
    help="Blocks counter-trend signals unless RSI-14 reaches extreme exhaustion (<30 or >70).",
)
bt_horizon = st.sidebar.selectbox(
    "Forecast / Backtest Horizon (Days)",
    options=[5, 20],
    index=0,
)

# --- Main Data Loading ---
df = load_data()
latest = df.tail(1)
as_of_date = str(latest["date"][0])
spot_price = float(latest["copper_close"][0])
dist_sma50 = float(latest["dist_sma_50"][0]) if "dist_sma_50" in latest.columns else 0.0
rsi_14 = float(latest["copper_rsi_14"][0]) if "copper_rsi_14" in latest.columns else 50.0

# Model Inference
model_5d, feats_5d = load_model("lgb_copper_5d.pkl")
model_20d, feats_20d = load_model("lgb_copper_20d.pkl")

prob_5d = float(model_5d.predict(latest.select(feats_5d).to_numpy())[0]) if model_5d else 0.50
prob_20d = float(model_20d.predict(latest.select(feats_20d).to_numpy())[0]) if model_20d else 0.50
blended_prob = (0.5 * prob_5d) + (0.5 * prob_20d)

# Volatility & ATR Reference Bands
atr = float(latest["copper_vol_20d"][0]) * spot_price * np.sqrt(20) if "copper_vol_20d" in latest.columns else 0.08
upper_thresh = conviction_pct / 100.0
lower_thresh = 1.0 - upper_thresh

raw_bias = "NEUTRAL"
if blended_prob >= upper_thresh:
    raw_bias = "BULLISH"
elif blended_prob <= lower_thresh:
    raw_bias = "BEARISH"

filter_note = ""
if use_trend_filter and raw_bias != "NEUTRAL":
    if raw_bias == "BULLISH" and dist_sma50 < 0 and rsi_14 > 30:
        raw_bias = "NEUTRAL"
        filter_note = "Regime Guardrail Active: Bullish ML signal filtered because price is below its 50-Day SMA."
    elif raw_bias == "BEARISH" and dist_sma50 > 0 and rsi_14 < 70:
        raw_bias = "NEUTRAL"
        filter_note = "Regime Guardrail Active: Bearish ML signal filtered because price is above its 50-Day SMA."

if raw_bias == "BULLISH":
    bias = "BULLISH (LONG)"
    bias_color = "green"
    upside_band = round(spot_price + (1.5 * atr), 4)
    invalidation_band = round(spot_price - (1.2 * atr), 4)
elif raw_bias == "BEARISH":
    bias = "BEARISH (SHORT)"
    bias_color = "red"
    upside_band = round(spot_price - (1.5 * atr), 4)
    invalidation_band = round(spot_price + (1.2 * atr), 4)
else:
    bias = "NEUTRAL / REGIME FILTERED"
    bias_color = "gray"
    upside_band = round(spot_price + (1.5 * atr), 4)
    invalidation_band = round(spot_price - (1.2 * atr), 4)

# --- Header Metrics ---
st.title("Demand-Side Quantitative Forecasting Pipeline: COMEX Copper (`HG=F`)")
st.markdown(
    f"**As-Of Date:** `{as_of_date}` | **Spot Reference:** `${spot_price:.4f}/lb` | "
    f"**50D SMA Dist:** `{dist_sma50 * 100.0:+.2f}%` | **RSI-14:** `{rsi_14:.1f}`"
)

col1, col2, col3, col4 = st.columns(4)
col1.metric("5D Bullish Probability", f"{prob_5d * 100.0:.1f}%", delta=f"{(prob_5d - 0.5) * 100.0:+.1f}% vs Neutral")
col2.metric("20D Bullish Probability", f"{prob_20d * 100.0:.1f}%", delta=f"{(prob_20d - 0.5) * 100.0:+.1f}% vs Neutral")
col3.metric("Blended Demand Score", f"{blended_prob * 100.0:.1f}%")
col4.metric("Active Regime Signal", bias)

if filter_note:
    st.warning(f"🛡️ **{filter_note}**")

st.markdown("---")

tab1, tab2, tab3, tab4 = st.tabs([
    "🎯 Signal & Regime Overview",
    "📡 Data Sources & Demand Indicators",
    "📊 Macro & Positioning Charts",
    "🧪 Walk-Forward Backtest",
])

with tab1:
    st.subheader("Current Demand-Side Model Readout & Volatility Bands")
    sig_col1, sig_col2 = st.columns([1, 1])

    daily_vol = float(latest["copper_vol_20d"][0]) if "copper_vol_20d" in latest.columns else 0.015

    with sig_col1:
        st.markdown(f"#### Directional Regime: :{bias_color}[**{bias}**]")
        st.write(
            "Combines 5-day tactical momentum and 20-day macro liquidity probabilities "
            "with a 50-day moving average trend filter to isolate high-conviction demand shifts."
        )
        signal_table = {
            "Active Regime Stance": bias,
            "5-Day Model Probability": f"{prob_5d * 100.0:.1f}%",
            "20-Day Model Probability": f"{prob_20d * 100.0:.1f}%",
            "Blended Conviction Score": f"{blended_prob * 100.0:.1f}% (Threshold: {conviction_pct}%)",
            "20-Day Annualized Volatility": f"{daily_vol * np.sqrt(252) * 100.0:.1f}%",
        }
        st.table(signal_table)

    with sig_col2:
        st.markdown("#### ATR-Scaled Reference Levels")
        st.write("Volatility-normalized price boundaries derived from 20-day realized copper volatility:")
        vol_table = {
            "Current Spot Reference": f"${spot_price:.4f} / lb",
            "20-Day ATR Estimate": f"${atr:.4f} / lb",
            "1.5x ATR Directional Target": f"${upside_band:.4f} / lb",
            "1.2x ATR Regime Invalidation": f"${invalidation_band:.4f} / lb",
            "Evaluation Horizon": f"{bt_horizon} Trading Days",
        }
        st.table(vol_table)

    st.markdown("---")
    st.subheader("COMEX Copper Price & Forward Trajectory Projection (T+5 / T+20)")
    st.caption(
        "Projects expected drift from 5D and 20D directional probabilities bounded by a ±1σ realized volatility cone."
    )

    hist_df = df.tail(60).to_pandas()
    last_dt = datetime.strptime(as_of_date, "%Y-%m-%d")

    dt_5d = last_dt + timedelta(days=7)
    dt_20d = last_dt + timedelta(days=28)

    edge_5d = (prob_5d - 0.5) * 2.0
    edge_20d = (prob_20d - 0.5) * 2.0
    regime_scale = 0.25 if "NEUTRAL" in bias else 1.0

    sigma_5d = spot_price * daily_vol * np.sqrt(5)
    sigma_20d = spot_price * daily_vol * np.sqrt(20)

    proj_5d = spot_price + (edge_5d * sigma_5d * regime_scale)
    proj_20d = spot_price + (edge_20d * sigma_20d * regime_scale)

    traj_dates = [last_dt, dt_5d, dt_20d]
    traj_mid = [spot_price, proj_5d, proj_20d]
    traj_upper = [spot_price, proj_5d + sigma_5d, proj_20d + sigma_20d]
    traj_lower = [spot_price, proj_5d - sigma_5d, proj_20d - sigma_20d]

    traj_fig = go.Figure()

    traj_fig.add_trace(go.Scatter(
        x=hist_df["date"],
        y=hist_df["copper_close"],
        mode="lines",
        name="Historical Copper Close ($/lb)",
        line=dict(color="#d97706", width=2.5),
    ))

    if "copper_sma_50" in hist_df.columns:
        traj_fig.add_trace(go.Scatter(
            x=hist_df["date"],
            y=hist_df["copper_sma_50"],
            mode="lines",
            name="50-Day SMA",
            line=dict(color="#38bdf8", width=1.5, dash="dot"),
        ))

    traj_fig.add_trace(go.Scatter(
        x=traj_dates + traj_dates[::-1],
        y=traj_upper + traj_lower[::-1],
        fill="toself",
        fillcolor="rgba(16, 185, 129, 0.15)" if blended_prob >= 0.5 else "rgba(239, 68, 68, 0.15)",
        line=dict(color="rgba(255,255,255,0)"),
        hoverinfo="skip",
        showlegend=True,
        name="±1σ Volatility Cone",
    ))

    traj_fig.add_trace(go.Scatter(
        x=traj_dates,
        y=traj_mid,
        mode="lines+markers",
        name=f"Model Trajectory ({bias})",
        line=dict(
            color="#10b981" if blended_prob >= 0.5 else "#ef4444",
            width=2.5,
            dash="dash",
        ),
        marker=dict(size=8),
    ))

    traj_fig.update_layout(
        template="plotly_dark",
        height=420,
        margin=dict(l=20, r=20, t=30, b=20),
        yaxis_title="COMEX Copper ($/lb)",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    st.plotly_chart(traj_fig, width="stretch")

with tab2:
    st.subheader("Data Ingestion Sources & Latest Cleaned Values")
    st.caption(f"Snapshot of point-in-time harmonized inputs as of {as_of_date} (leakage-safe join_asof alignment).")

    def get_val(col: str, fmt: str = "{:.2f}"):
        if col in latest.columns and latest[col][0] is not None:
            return fmt.format(float(latest[col][0]))
        return "N/A"

    col_src1, col_src2 = st.columns(2)

    with col_src1:
        st.markdown("#### 1. Upstream Data Sources (Cleaned Latest State)")
        sources_summary = [
            {
                "Pillar": "Market & Cross-Asset",
                "Source": "Yahoo Finance (yfinance)",
                "Feed / Ticker": "COMEX Copper (HG=F)",
                "Latest Cleaned Value": f"${get_val('copper_close', '{:.4f}')}/lb",
            },
            {
                "Pillar": "Market & Cross-Asset",
                "Source": "Yahoo Finance (yfinance)",
                "Feed / Ticker": "Copper Miners ETF (COPX)",
                "Latest Cleaned Value": f"${get_val('copper_miners_etf_close', '{:.2f}')}",
            },
            {
                "Pillar": "Market & Cross-Asset",
                "Source": "Yahoo Finance (yfinance)",
                "Feed / Ticker": "Gold (GC=F) / Crude Oil (CL=F)",
                "Latest Cleaned Value": f"${get_val('gold_close', '{:.1f}')} / ${get_val('crude_oil_close', '{:.2f}')}",
            },
            {
                "Pillar": "Market & Cross-Asset",
                "Source": "Yahoo Finance (yfinance)",
                "Feed / Ticker": "US Dollar Index (DX-Y.NYB) / 10Y Yield",
                "Latest Cleaned Value": f"{get_val('us_dollar_index_close', '{:.2f}')} / {get_val('ten_year_yield_close', '{:.2f}')}%",
            },
            {
                "Pillar": "Macroeconomic Liquidity",
                "Source": "Federal Reserve (FRED API)",
                "Feed / Ticker": "US M2 Money Supply (WM2NS)",
                "Latest Cleaned Value": f"${get_val('us_m2_money_supply', '{:,.1f}')}B",
            },
            {
                "Pillar": "Macroeconomic Liquidity",
                "Source": "Federal Reserve (FRED API)",
                "Feed / Ticker": "Fed Total Assets (WALCL)",
                "Latest Cleaned Value": f"${get_val('fed_total_assets', '{:,.0f}')}M",
            },
            {
                "Pillar": "Macroeconomic Liquidity",
                "Source": "Federal Reserve (FRED API)",
                "Feed / Ticker": "US Industrial Production (INDPRO)",
                "Latest Cleaned Value": f"{get_val('us_industrial_production', '{:.2f}')}",
            },
            {
                "Pillar": "Institutional Positioning",
                "Source": "CFTC Socrata Open Data API",
                "Feed / Ticker": "Disaggregated COT (Managed Money Net)",
                "Latest Cleaned Value": f"{get_val('managed_money_net', '{:,.0f}')} contracts",
            },
            {
                "Pillar": "Physical Inventory",
                "Source": "LME Public Warehouse Data",
                "Feed / Ticker": "On-Warrant Stocks & Cash-3M Spread",
                "Latest Cleaned Value": f"{get_val('lme_stock_mt', '{:,.0f}')} MT (${get_val('lme_cash_3m_spread', '{:+.2f}')}/t)",
            },
        ]
        st.dataframe(sources_summary, width="stretch", hide_index=True)

    with col_src2:
        st.markdown("#### 2. Engineered Demand-Side Financial Indicators")
        indicators_summary = [
            {
                "Indicator": "Copper / Gold Ratio (60D Z-Score)",
                "Demand Signal": "Industrial expansion vs. defensive safe-haven demand",
                "Current Value": f"{get_val('copper_gold_ratio', '{:.5f}')} ({get_val('copper_gold_ratio_z60', '{:+.2f}')} σ)",
            },
            {
                "Indicator": "Copper / Crude Oil Ratio",
                "Demand Signal": "Electrification & capex demand vs. energy input inflation",
                "Current Value": f"{get_val('copper_oil_ratio', '{:.4f}')}",
            },
            {
                "Indicator": "Miner vs. Copper Lead-Lag (60D Z-Score)",
                "Demand Signal": "Equity capital pricing forward demand ahead of spot",
                "Current Value": f"{get_val('miner_copper_ratio_z60', '{:+.2f}')} σ",
            },
            {
                "Indicator": "M2 Money Supply 20D Growth",
                "Demand Signal": "Global liquidity impulse driving cyclical restocking",
                "Current Value": f"{float(latest['m2_growth_20d'][0]) * 100.0:+.2f}%" if "m2_growth_20d" in latest.columns else "N/A",
            },
            {
                "Indicator": "Speculative Net % of Open Interest",
                "Demand Signal": "CTA / Hedge fund positioning & 1-Year crowding rank",
                "Current Value": f"{float(latest['managed_money_net_pct_oi'][0]) * 100.0:+.2f}% ({float(latest['spec_positioning_pct_1y'][0]) * 100.0:.1f}th pct)" if "managed_money_net_pct_oi" in latest.columns else "N/A",
            },
            {
                "Indicator": "50-Day & 200-Day SMA Distance",
                "Demand Signal": "Medium- and long-term structural trend regime",
                "Current Value": f"{float(latest['dist_sma_50'][0]) * 100.0:+.2f}% (50D) / {float(latest['dist_sma_200'][0]) * 100.0:+.2f}% (200D)" if "dist_sma_50" in latest.columns else "N/A",
            },
            {
                "Indicator": "14-Day RSI & 20D Realized Volatility",
                "Demand Signal": "Momentum exhaustion & regime risk scaling",
                "Current Value": f"RSI {get_val('copper_rsi_14', '{:.1f}')} | Vol {float(latest['copper_vol_20d'][0]) * 100.0:.2f}%" if "copper_rsi_14" in latest.columns else "N/A",
            },
        ]
        st.dataframe(indicators_summary, width="stretch", hide_index=True)

with tab3:
    st.subheader("Cross-Asset & Fundamental Indicators")
    recent_df = df.tail(180).to_pandas()

    fig = make_subplots(
        rows=3, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.06,
        subplot_titles=(
            "COMEX Copper Close vs 50-Day SMA ($/lb)",
            "LME Physical Warehouse Stocks (MT) & Cash/3M Spread ($/t)",
            "CFTC Speculative Managed Money Net Positioning (% of OI)",
        ),
    )

    fig.add_trace(go.Scatter(x=recent_df["date"], y=recent_df["copper_close"], name="Copper ($/lb)", line=dict(color="#d97706", width=2)), row=1, col=1)
    if "copper_sma_50" in recent_df.columns:
        fig.add_trace(go.Scatter(x=recent_df["date"], y=recent_df["copper_sma_50"], name="50D SMA", line=dict(color="#38bdf8", width=1.5, dash="dot")), row=1, col=1)

    if "lme_stock_mt" in recent_df.columns:
        fig.add_trace(go.Scatter(x=recent_df["date"], y=recent_df["lme_stock_mt"], name="LME Stock (MT)", line=dict(color="#2563eb", width=1.5)), row=2, col=1)
    if "lme_cash_3m_spread" in recent_df.columns:
        fig.add_trace(go.Bar(x=recent_df["date"], y=recent_df["lme_cash_3m_spread"], name="Cash-3M Spread ($/t)", marker_color="#10b981"), row=2, col=1)

    if "managed_money_net_pct_oi" in recent_df.columns:
        fig.add_trace(go.Scatter(x=recent_df["date"], y=recent_df["managed_money_net_pct_oi"] * 100.0, name="Spec Net % OI", line=dict(color="#8b5cf6", width=2)), row=3, col=1)

    fig.update_layout(height=800, template="plotly_dark", showlegend=True, margin=dict(l=20, r=20, t=40, b=20))
    st.plotly_chart(fig, width="stretch")

with tab4:
    st.subheader("Out-of-Sample Purged Walk-Forward Validation")
    st.caption("Evaluates strictly unseen historical periods using stationary demand features and 50-day regime filtering (normalized to 100.0 base index).")

    with st.spinner("Running out-of-sample walk-forward validation..."):
        bt_results = run_historical_backtest(
            initial_capital=100.0,
            risk_pct=1.0,
            spread_cost=0.0,
            holding_horizon=bt_horizon,
            conviction_threshold=conviction_pct / 100.0,
            use_trend_filter=use_trend_filter,
        )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Directional Accuracy Score", f"{bt_results['accuracy_pct']:.2f}%", f"{bt_results['correct_calls']}/{bt_results['total_trades']} calls")
    m2.metric("Gross Win Rate", f"{bt_results['win_rate_pct']:.2f}%")
    m3.metric("Normalized Index (Base 100)", f"{bt_results['final_equity']:.2f}", f"{bt_results['net_return_pct']:+.2f}%")
    m4.metric("Total Evaluated Signals", f"{bt_results['total_trades']}")

    if not bt_results["equity_df"].is_empty():
        eq_pd = bt_results["equity_df"].to_pandas()
        eq_fig = go.Figure()
        eq_fig.add_trace(go.Scatter(
            x=eq_pd["date"],
            y=eq_pd["equity"],
            mode="lines",
            name="Normalized Strategy Index",
            line=dict(color="#10b981", width=2),
        ))
        eq_fig.add_hline(y=100.0, line_dash="dash", line_color="gray", annotation_text="Base 100.0")
        eq_fig.update_layout(
            title="Out-of-Sample Cumulative Signal Performance (Normalized Index, Base = 100.0)",
            template="plotly_dark",
            height=400,
            margin=dict(l=20, r=20, t=40, b=20),
        )
        st.plotly_chart(eq_fig, width="stretch")

    if not bt_results["trades_df"].is_empty():
        st.markdown("#### Historical Signal Audit Log (Most Recent 25 Signals)")
        audit_df = bt_results["trades_df"].tail(25).drop(["pnl_gbp", "equity_gbp"]).to_pandas()
        st.dataframe(audit_df, width="stretch", hide_index=True)