"""
GOLD LAB - Streamlit Dashboard for Paper Trading & Backtest Analysis
Real-time monitoring, trade visualization, and performance analytics.
"""

from __future__ import annotations
import sys
from pathlib import Path
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any

import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import numpy as np

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from config.settings import load_settings
from core.event_engine import EventEngine
from core.portfolio import Portfolio
from risk.risk_manager import RiskManager
from risk.position_sizing import FixedRiskSizer
from strategies.ema_chop_strategy import create_ema_chop_strategy
from backtest.backtest_runner import run_backtest, load_result, BacktestResult
from paper.paper_broker import create_paper_broker


# Page config
st.set_page_config(
    page_title="GOLD LAB - XAU/USD Algo Research",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .metric-card {
        background-color: #1e1e1e;
        padding: 1rem;
        border-radius: 0.5rem;
        border: 1px solid #333;
    }
    .positive { color: #00ff88; }
    .negative { color: #ff4444; }
    .neutral { color: #ffaa00; }
    .stButton>button {
        width: 100%;
    }
</style>
""", unsafe_allow_html=True)


# ==================== Session State ====================
if "paper_broker" not in st.session_state:
    st.session_state.paper_broker = None
if "backtest_result" not in st.session_state:
    st.session_state.backtest_result = None
if "price_history" not in st.session_state:
    st.session_state.price_history = []
if "equity_history" not in st.session_state:
    st.session_state.equity_history = []


# ==================== Helper Functions ====================
@st.cache_data
def load_backtest_result(filepath: str) -> Optional[BacktestResult]:
    """Load cached backtest result."""
    try:
        return load_result(filepath)
    except Exception as e:
        st.error(f"Failed to load result: {e}")
        return None


def create_equity_chart(result: BacktestResult) -> go.Figure:
    """Create equity curve chart."""
    if not result.equity_curve:
        return go.Figure()
    
    df = pd.DataFrame(result.equity_curve, columns=["timestamp", "equity"])
    
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df["timestamp"],
        y=df["equity"],
        mode="lines",
        name="Equity",
        line=dict(color="#00ff88", width=2),
        fill="tozeroy",
        fillcolor="rgba(0, 255, 136, 0.1)"
    ))
    
    # Add initial balance line
    fig.add_hline(
        y=result.initial_balance,
        line_dash="dash",
        line_color="gray",
        annotation_text="Initial Balance"
    )
    
    fig.update_layout(
        title="Equity Curve",
        xaxis_title="Time",
        yaxis_title="Equity ($)",
        template="plotly_dark",
        height=400,
        showlegend=False,
        margin=dict(l=50, r=20, t=50, b=50)
    )
    return fig


def create_drawdown_chart(result: BacktestResult) -> go.Figure:
    """Create drawdown chart."""
    if not result.equity_curve:
        return go.Figure()
    
    df = pd.DataFrame(result.equity_curve, columns=["timestamp", "equity"])
    df["peak"] = df["equity"].cummax()
    df["drawdown"] = (df["peak"] - df["equity"]) / df["peak"] * 100
    
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df["timestamp"],
        y=-df["drawdown"],  # Negative for underwater chart
        mode="lines",
        name="Drawdown",
        line=dict(color="#ff4444", width=1),
        fill="tozeroy",
        fillcolor="rgba(255, 68, 68, 0.2)"
    ))
    
    fig.update_layout(
        title="Drawdown (%)",
        xaxis_title="Time",
        yaxis_title="Drawdown %",
        template="plotly_dark",
        height=300,
        showlegend=False,
        margin=dict(l=50, r=20, t=50, b=50)
    )
    return fig


def create_trades_chart(result: BacktestResult) -> go.Figure:
    """Create trade PnL distribution chart."""
    if not result.trades:
        return go.Figure()
    
    pnls = [t.net_pnl for t in result.trades]
    
    fig = go.Figure()
    fig.add_trace(go.Histogram(
        x=pnls,
        nbinsx=30,
        name="Trade PnL",
        marker_color="#00ff88",
        opacity=0.7
    ))
    
    fig.add_vline(x=0, line_dash="dash", line_color="white")
    
    fig.update_layout(
        title="Trade PnL Distribution",
        xaxis_title="Net PnL ($)",
        yaxis_title="Frequency",
        template="plotly_dark",
        height=300,
        showlegend=False,
        margin=dict(l=50, r=20, t=50, b=50)
    )
    return fig


def create_monthly_returns_chart(result: BacktestResult) -> go.Figure:
    """Create monthly returns heatmap."""
    if not result.trades:
        return go.Figure()
    
    df = pd.DataFrame([{
        "date": t.entry_time,
        "pnl": t.net_pnl
    } for t in result.trades])
    
    df["year_month"] = df["date"].dt.to_period("M")
    monthly = df.groupby("year_month")["pnl"].sum().reset_index()
    monthly["year_month_str"] = monthly["year_month"].astype(str)
    
    colors = ["#00ff88" if x > 0 else "#ff4444" for x in monthly["pnl"]]
    
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=monthly["year_month_str"],
        y=monthly["pnl"],
        marker_color=colors,
        name="Monthly PnL"
    ))
    
    fig.update_layout(
        title="Monthly Returns",
        xaxis_title="Month",
        yaxis_title="PnL ($)",
        template="plotly_dark",
        height=300,
        showlegend=False,
        margin=dict(l=50, r=20, t=50, b=50)
    )
    return fig


# ==================== Pages ====================
def page_backtest():
    """Backtest page."""
    st.title("📊 Historical Backtest")
    
    col1, col2 = st.columns([1, 3])
    
    with col1:
        st.subheader("Configuration")
        
        config_file = st.text_input("Config File", "config/settings.yaml")
        
        start_date = st.date_input("Start Date", value=None)
        end_date = st.date_input("End Date", value=None)
        
        speed = st.selectbox("Replay Speed", ["max", "1000x", "100x", "10x", "1x"], index=0)
        
        output_file = st.text_input("Output File", "results/backtest_result.json")
        
        if st.button("🚀 Run Backtest", type="primary"):
            with st.spinner("Running backtest..."):
                # Progress placeholder
                progress_bar = st.progress(0)
                status_text = st.empty()
                
                def progress_cb(current, total):
                    progress_bar.progress(current / total)
                    status_text.text(f"Processing candle {current}/{total} ({(current/total)*100:.1f}%)")
                
                # Strategy config
                settings = load_settings(config_file)
                strategy_config = {
                    "name": "EMAChop_Gold_M5",
                    "symbol": settings.simulation.symbol,
                    "timeframe": "M5",
                    "ema9_len": 9,
                    "ema20_len": 20,
                    "ema50_len": 50,
                    "chop_len": 14,
                    "chop_high_threshold": 55.0,
                    "chop_trend_threshold": 52.0,
                    "chop_exhaustion_threshold": 38.2,
                    "sl_distance": 3.50,
                    "tp_distance": 7.00,
                    "max_sl_distance": 4.00,
                    "max_ema50_distance": 2.50,
                    "max_spread": 0.60,
                    "max_pullback_candles": 3,
                    "risk_per_trade_pct": settings.risk.risk_per_trade_pct,
                    "max_daily_losses": 2,
                }
                
                config = {"strategy": strategy_config}
                
                start_dt = datetime.combine(start_date, datetime.min.time()) if start_date else None
                end_dt = datetime.combine(end_date, datetime.min.time()) if end_date else None
                
                result = run_backtest(
                    config=config,
                    start_date=start_dt,
                    end_date=end_dt,
                    speed=speed,
                )
                
                st.session_state.backtest_result = result
                
                # Save
                Path(output_file).parent.mkdir(parents=True, exist_ok=True)
                from backtest.backtest_runner import save_result
                save_result(result, output_file)
                
                progress_bar.progress(1.0)
                status_text.text("✅ Backtest complete!")
                st.success(f"Backtest complete! {result.total_trades} trades, {result.total_return_pct:+.2f}% return")
                st.rerun()
        
        # Load existing result
        st.divider()
        st.subheader("Load Results")
        result_files = list(Path("results").glob("*.json")) if Path("results").exists() else []
        if result_files:
            selected = st.selectbox("Select Result", [str(f) for f in result_files])
            if st.button("Load"):
                result = load_backtest_result(selected)
                if result:
                    st.session_state.backtest_result = result
                    st.success("Loaded!")
                    st.rerun()
    
    with col2:
        if st.session_state.backtest_result:
            result = st.session_state.backtest_result
            display_backtest_results(result)
        else:
            st.info("Run a backtest or load results to see analysis")


def display_backtest_result(result: BacktestResult):
    """Display backtest results in dashboard."""
    # Key metrics row
    col1, col2, col3, col4, col5, col6 = st.columns(6)
    
    with col1:
        delta_color = "normal" if result.total_return_pct >= 0 else "inverse"
        st.metric("Total Return", f"{result.total_return_pct:+.2f}%", delta=f"${result.final_balance - result.initial_balance:+,.2f}", delta_color=delta_color)
    
    with col2:
        st.metric("Final Equity", f"${result.final_balance:,.2f}")
    
    with col3:
        st.metric("Win Rate", f"{result.win_rate:.1f}%")
    
    with col4:
        st.metric("Profit Factor", f"{result.profit_factor:.2f}")
    
    with col5:
        st.metric("Max Drawdown", f"{result.max_drawdown_pct:.2f}%")
    
    with col6:
        st.metric("Sharpe Ratio", f"{result.sharpe_ratio:.2f}")
    
    # Charts
    col1, col2 = st.columns(2)
    
    with col1:
        st.plotly_chart(create_equity_chart(result), use_container_width=True)
        st.plotly_chart(create_trades_chart(result), use_container_width=True)
    
    with col2:
        st.plotly_chart(create_drawdown_chart(result), use_container_width=True)
        st.plotly_chart(create_monthly_returns_chart(result), use_container_width=True)
    
    # Trade table
    if result.trades:
        st.subheader("Trade History")
        
        trades_df = pd.DataFrame([{
            "Entry Time": t.entry_time.strftime("%Y-%m-%d %H:%M"),
            "Exit Time": t.exit_time.strftime("%Y-%m-%d %H:%M"),
            "Side": t.side,
            "Entry": f"{t.entry_price:.2f}",
            "Exit": f"{t.exit_price:.2f}",
            "Size": f"{t.size:.2f}",
            "PnL": f"${t.net_pnl:+.2f}",
            "Pips": f"{t.pnl_pips:+.1f}",
            "Duration": f"{t.duration_minutes}m",
            "Reason": t.exit_reason,
        } for t in result.trades])
        
        # Color code PnL
        def color_pnl(val):
            if val.startswith("$-"):
                return "color: #ff4444"
            elif val.startswith("$"):
                return "color: #00ff88"
            return ""
        
        st.dataframe(
            trades_df.style.applymap(color_pnl, subset=["PnL"]),
            use_container_width=True,
            height=400
        )


def page_paper_trading():
    """Paper trading page."""
    st.title("📈 Paper Trading")
    
    if st.session_state.paper_broker is None:
        st.info("Paper broker not initialized. Configure and start below.")
    
    col1, col2 = st.columns([1, 2])
    
    with col1:
        st.subheader("Broker Controls")
        
        config_file = st.text_input("Config File", "config/settings.yaml", key="paper_config")
        
        if st.session_state.paper_broker is None:
            if st.button("Initialize Broker", type="primary"):
                initialize_paper_broker(config_file)
                st.success("Broker initialized!")
                st.rerun()
        else:
            broker = st.session_state.paper_broker
            
            # Account summary
            summary = broker.get_account_summary()
            
            m1, m2, m3 = st.columns(3)
            with m1:
                st.metric("Balance", f"${summary['balance']:,.2f}")
            with m2:
                st.metric("Equity", f"${summary['equity']:,.2f}")
            with m3:
                st.metric("Free Margin", f"${summary['free_margin']:,.2f}")
            
            m1, m2, m3 = st.columns(3)
            with m1:
                st.metric("Open Trades", summary['open_trades'])
            with m2:
                st.metric("Total Trades", summary['total_trades'])
            with m3:
                dd_color = "normal" if summary['drawdown_pct'] < 5 else "inverse"
                st.metric("Drawdown", f"{summary['drawdown_pct']:.2f}%")
            
            # Price display
            if summary['current_bid'] > 0:
                st.metric("Current Price", f"Bid: {summary['current_bid']:.2f} | Ask: {summary['current_ask']:.2f}",
                         delta=f"Spread: {summary['spread']:.2f}")
            
            # Controls
            col_start, col_pause, col_stop = st.columns(3)
            
            with col_start:
                if st.button("▶️ Start", disabled=summary['is_running']):
                    broker.start()
                    st.rerun()
            
            with col_pause:
                if st.button("⏸️ Pause", disabled=not summary['is_running'] or summary['is_paused']):
                    broker.pause()
                    st.rerun()
            
            with col_stop:
                if st.button("⏹️ Stop", disabled=not summary['is_running']):
                    broker.stop()
                    st.rerun()
            
            # Manual price input (for testing)
            st.divider()
            st.subheader("Manual Price Feed (Testing)")
            bid_input = st.number_input("Bid", value=float(summary['current_bid']), format="%.2f")
            ask_input = st.number_input("Ask", value=float(summary['current_ask']), format="%.2f")
            
            if st.button("Send Price Update"):
                broker.on_price_update(bid_input, ask_input)
                st.success("Price updated!")
                st.rerun()
    
    with col2:
        if st.session_state.paper_broker:
            broker = st.session_state.paper_broker
            
            # Open trades
            st.subheader("Open Positions")
            open_trades = broker.get_open_trades()
            if open_trades:
                for trade in open_trades:
                    with st.container():
                        c1, c2, c3, c4, c5 = st.columns([2, 1, 1, 1, 1])
                        with c1:
                            st.write(f"**{trade.side}** {trade.size} lots @ {trade.entry_price:.2f}")
                        with c2:
                            st.write(f"SL: {trade.stop_loss:.2f}")
                        with c3:
                            st.write(f"TP: {trade.take_profit:.2f}")
                        with c4:
                            # Calculate unrealized PnL
                            bid, ask = summary['current_bid'], summary['current_ask']
                            if trade.side == "LONG":
                                unrealized = (bid - trade.entry_price) * trade.size * 100
                            else:
                                unrealized = (trade.entry_price - ask) * trade.size * 100
                            color = "🟢" if unrealized >= 0 else "🔴"
                            st.write(f"{color} ${unrealized:+.2f}")
                        with c5:
                            if st.button("Close", key=f"close_{trade.trade_id}"):
                                broker.manual_close(trade.trade_id)
                                st.rerun()
            else:
                st.info("No open positions")
            
            # Recent closed trades
            st.subheader("Recent Closed Trades")
            closed_trades = broker.get_closed_trades()[-10:]
            if closed_trades:
                trades_df = pd.DataFrame([{
                    "Time": t.entry_time.strftime("%H:%M"),
                    "Side": t.side,
                    "Entry": f"{t.entry_price:.2f}",
                    "Exit": f"{t.exit_price:.2f}",
                    "Size": f"{t.size:.2f}",
                    "PnL": f"${t.net_pnl:+.2f}",
                    "Reason": t.exit_reason,
                } for t in closed_trades])
                st.dataframe(trades_df, use_container_width=True)
            
            # Equity chart (live)
            if st.session_state.equity_history:
                st.subheader("Live Equity Curve")
                df = pd.DataFrame(st.session_state.equity_history, columns=["time", "equity"])
                fig = go.Figure()
                fig.add_trace(go.Scatter(x=df["time"], y=df["equity"], mode="lines", line=dict(color="#00ff88")))
                fig.update_layout(template="plotly_dark", height=300, margin=dict(l=50, r=20, t=30, b=30))
                st.plotly_chart(fig, use_container_width=True)


def page_analysis():
    """Analysis page for backtest results."""
    st.title("🔍 Strategy Analysis")
    
    # Load result
    result_files = list(Path("results").glob("*.json")) if Path("results").exists() else []
    
    if not result_files:
        st.warning("No backtest results found. Run a backtest first.")
        return
    
    selected = st.selectbox("Select Result", [str(f) for f in result_files])
    result = load_backtest_result(selected)
    
    if not result:
        return
    
    # Tabs for different analyses
    tab1, tab2, tab3, tab4 = st.tabs(["📊 Overview", "📈 Trades", "📉 Risk", "⚙️ Parameters"])
    
    with tab1:
        display_backtest_result(result)
    
    with tab2:
        st.subheader("Trade Analysis")
        
        if result.trades:
            # Win/Loss by hour
            df = pd.DataFrame([{
                "hour": t.entry_time.hour,
                "pnl": t.net_pnl,
                "side": t.side,
                "reason": t.exit_reason,
            } for t in result.trades])
            
            col1, col2 = st.columns(2)
            
            with col1:
                # PnL by hour
                hourly = df.groupby("hour")["pnl"].sum().reset_index()
                fig = go.Figure()
                colors = ["#00ff88" if x > 0 else "#ff4444" for x in hourly["pnl"]]
                fig.add_trace(go.Bar(x=hourly["hour"], y=hourly["pnl"], marker_color=colors))
                fig.update_layout(title="PnL by Hour", template="plotly_dark", height=350)
                st.plotly_chart(fig, use_container_width=True)
            
            with col2:
                # Exit reasons
                reasons = df["reason"].value_counts()
                fig = go.Figure()
                fig.add_trace(go.Pie(labels=reasons.index, values=reasons.values, hole=0.4))
                fig.update_layout(title="Exit Reasons", template="plotly_dark", height=350)
                st.plotly_chart(fig, use_container_width=True)
            
            # MAE/MFE analysis
            st.subheader("MAE / MFE Analysis")
            mae_data = [t.mae for t in result.trades]
            mfe_data = [t.mfe for t in result.trades]
            
            col1, col2 = st.columns(2)
            with col1:
                fig = go.Figure()
                fig.add_trace(go.Histogram(x=mae_data, nbinsx=20, name="MAE", marker_color="#ff4444", opacity=0.7))
                fig.update_layout(title="Maximum Adverse Excursion", template="plotly_dark", height=300)
                st.plotly_chart(fig, use_container_width=True)
            
            with col2:
                fig = go.Figure()
                fig.add_trace(go.Histogram(x=mfe_data, nbinsx=20, name="MFE", marker_color="#00ff88", opacity=0.7))
                fig.update_layout(title="Maximum Favorable Excursion", template="plotly_dark", height=300)
                st.plotly_chart(fig, use_container_width=True)
    
    with tab3:
        st.subheader("Risk Analysis")
        
        # Drawdown periods
        if result.equity_curve:
            df = pd.DataFrame(result.equity_curve, columns=["timestamp", "equity"])
            df["peak"] = df["equity"].cummax()
            df["drawdown"] = (df["peak"] - df["equity"]) / df["peak"] * 100
            
            # Find drawdown periods
            in_dd = df["drawdown"] > 0
            dd_periods = []
            start = None
            for i, (ts, row) in df.iterrows():
                if row["drawdown"] > 0 and start is None:
                    start = ts
                elif row["drawdown"] == 0 and start is not None:
                    dd_periods.append({
                        "start": start,
                        "end": ts,
                        "max_dd": df[(df["timestamp"] >= start) & (df["timestamp"] <= ts)]["drawdown"].max(),
                        "duration_hours": (ts - start).total_seconds() / 3600
                    })
                    start = None
            
            if dd_periods:
                dd_df = pd.DataFrame(dd_periods)
                st.dataframe(dd_df.sort_values("max_dd", ascending=False).head(10), use_container_width=True)
        
        # Consecutive wins/losses
        if result.trades:
            streaks = []
            current_streak = 0
            current_type = None
            
            for t in result.trades:
                is_win = t.net_pnl > 0
                if current_type is None:
                    current_type = "win" if is_win else "loss"
                    current_streak = 1
                elif (is_win and current_type == "win") or (not is_win and current_type == "loss"):
                    current_streak += 1
                else:
                    streaks.append({"type": current_type, "length": current_streak})
                    current_type = "win" if is_win else "loss"
                    current_streak = 1
            
            if current_streak > 0:
                streaks.append({"type": current_type, "length": current_streak})
            
            if streaks:
                streak_df = pd.DataFrame(streaks)
                col1, col2 = st.columns(2)
                with col1:
                    win_streaks = streak_df[streak_df["type"] == "win"]
                    if not win_streaks.empty:
                        st.metric("Longest Win Streak", win_streaks["length"].max())
                        st.metric("Avg Win Streak", f"{win_streaks['length'].mean():.1f}")
                with col2:
                    loss_streaks = streak_df[streak_df["type"] == "loss"]
                    if not loss_streaks.empty:
                        st.metric("Longest Loss Streak", loss_streaks["length"].max())
                        st.metric("Avg Loss Streak", f"{loss_streaks['length'].mean():.1f}")
    
    with tab4:
        st.subheader("Strategy Parameters")
        st.json(result.strategy_config)
        
        st.subheader("Risk Parameters")
        st.json(result.risk_config)


def initialize_paper_broker(config_file: str):
    """Initialize paper broker in session state."""
    settings = load_settings(config_file)
    
    event_engine = EventEngine(live_mode=True)
    portfolio = Portfolio(initial_balance=settings.simulation.initial_balance)
    risk_manager = RiskManager(settings.risk)
    position_sizer = FixedRiskSizer(settings.risk)
    
    strategy_config = {
        "name": "EMAChop_Gold_M5",
        "symbol": settings.simulation.symbol,
        "timeframe": "M5",
        "ema9_len": 9,
        "ema20_len": 20,
        "ema50_len": 50,
        "chop_len": 14,
        "chop_high_threshold": 55.0,
        "chop_trend_threshold": 52.0,
        "chop_exhaustion_threshold": 38.2,
        "sl_distance": 3.50,
        "tp_distance": 7.00,
        "max_sl_distance": 4.00,
        "max_ema50_distance": 2.50,
        "max_spread": 0.60,
        "max_pullback_candles": 3,
        "risk_per_trade_pct": settings.risk.risk_per_trade_pct,
        "max_daily_losses": 2,
    }
    
    strategy = create_ema_chop_strategy(event_engine, portfolio, strategy_config)
    
    broker_config = {
        "symbol": settings.simulation.symbol,
        "commission_per_lot": settings.simulation.commission_per_lot,
        "risk_per_trade_pct": settings.risk.risk_per_trade_pct,
        "spread": {},
        "slippage": {},
    }
    
    broker = create_paper_broker(portfolio, event_engine, risk_manager, position_sizer, broker_config)
    broker.set_strategy(strategy)
    
    # Set callbacks to update session state
    def on_price_update(bid, ask):
        st.session_state.price_history.append((datetime.now(), bid, ask))
        st.session_state.equity_history.append((datetime.now(), portfolio.equity))
        # Keep last 500 points
        if len(st.session_state.price_history) > 500:
            st.session_state.price_history = st.session_state.price_history[-500:]
        if len(st.session_state.equity_history) > 500:
            st.session_state.equity_history = st.session_state.equity_history[-500:]
    
    broker.set_price_callback(on_price_update)
    
    st.session_state.paper_broker = broker


# ==================== Main ====================
def main():
    # Sidebar
    with st.sidebar:
        st.title("🏆 GOLD LAB")
        st.caption("XAU/USD Algo Research System")
        
        page = st.radio(
            "Navigation",
            ["📊 Backtest", "📈 Paper Trading", "🔍 Analysis"],
            index=0
        )
        
        st.divider()
        
        # Quick stats if backtest loaded
        if st.session_state.backtest_result:
            r = st.session_state.backtest_result
            st.metric("Last Backtest Return", f"{r.total_return_pct:+.2f}%")
            st.metric("Trades", r.total_trades)
            st.metric("Win Rate", f"{r.win_rate:.1f}%")
        
        st.divider()
        st.caption("v1.0.0 | Event-Driven Architecture")
    
    # Route to page
    if page == "📊 Backtest":
        page_backtest()
    elif page == "📈 Paper Trading":
        page_paper_trading()
    elif page == "🔍 Analysis":
        page_analysis()


if __name__ == "__main__":
    main()