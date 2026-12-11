#!/usr/bin/env python3
"""
GOLD LAB - XAU/USD Algo Research System
Main entry point for backtesting, paper trading, and analysis.
"""

from __future__ import annotations
import argparse
import sys
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, Any

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from config.settings import load_settings
from core.event_engine import EventEngine
from core.portfolio import Portfolio
from risk.risk_manager import RiskManager
from risk.position_sizing import FixedRiskSizer
from strategies.ema_chop_strategy import create_ema_chop_strategy
from strategies.support_resistance_strategy import create_support_resistance_strategy
from strategies.vwap_strategy import create_vwap_strategy
from strategies.ema9_20_chop_strategy import create_ema9_20_chop_strategy
from backtest.backtest_runner import run_backtest, save_result, load_result
from paper.paper_broker import create_paper_broker
from core.debug_logger import configure_logging, get_logger


def get_strategy_config(strategy_name: str, settings) -> Dict[str, Any]:
    """Get configuration for a specific strategy."""
    
    base_config = {
        "strategy_type": strategy_name,
        "symbol": settings.simulation.symbol,
        "timeframe": "M5",
        "risk_per_trade_pct": settings.risk.risk_per_trade_pct,
    }
    
    if strategy_name == "ema_chop":
        return {
            **base_config,
            "name": "EMAChop_Gold_M5",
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
            "max_ema50_distance": 5.00,
            "max_spread": 0.60,
            "max_pullback_candles": 3,
            "max_daily_losses": 2,
            "fixed_lot_size": 0.03,
        }
    elif strategy_name == "support_resistance":
        return {
            **base_config,
            "name": "SupportResistance_Gold_M5",
            "swing_lookback": 20,
            "min_swing_distance": 1.0,
            "cluster_threshold": 2.0,
            "min_touches": 2,
            "ema200_len": 200,
            "rejection_body_ratio": 0.3,
            "min_wick_size": 0.5,
            "sl_buffer": 1.0,
            "risk_reward": 2.0,
            "max_positions": 1,
            "use_session_filter": False,
        }
    elif strategy_name == "vwap_mean_reversion":
        return {
            **base_config,
            "name": "VWAP_MeanReversion_Gold_M5",
            "vwap_period": 20,
            "bb_std_dev": 2.0,
            "ema50_len": 50,
            "rejection_body_ratio": 0.4,
            "min_wick_size": 0.3,
            "sl_buffer": 0.5,
            "risk_reward": 1.5,
            "max_positions": 1,
            "session_start": 13,
            "session_end": 17,
            "use_session_filter": True,
        }
    elif strategy_name == "ema9_20_chop":
        return {
            **base_config,
            "name": "EMA9_20_CHOP_Scalp_Gold_M5",
            "ema9_len": 9,
            "ema20_len": 20,
            "chop_len": 14,
            "chop_exhausted": 38.2,
            "chop_green_max": 52.0,
            "chop_chop_min": 55.0,
            "chop_green_min": 38.5,
            "chop_prev_high_min": 55.0,
            "chop_sharply_down_threshold": -1.5,
            "sl_buffer_ema20": 1.50,
            "risk_reward": 2.0,
            "fixed_lot": 0.01,
            "max_pullback_candles": 3,
            "min_body_ratio_pullback": 0.5,
            "min_body_ratio_breakout": 1.5,
            "stretch_threshold": 5.0,
            "clean_space_min": 0.30,
            "daily_loss_limit": 8,
            "max_sl_distance": 5.00,
            # === v1.3 HF: multi-timeframe scalp ===
            # M15 confirms direction (EMA9/20 trend on aggregated M15 bars);
            # M5 times the actual order (breakout of the prior M15 bar or an
            # M5 pullback into EMA9). Target 10-15 trades/day.
            "hf_scalp": True,
            "hf_entry_style": "m15_combo",
            "use_m15_confirm": True,
            "m15_confirm_mode": "trend",
            "m15_confirm_chop_max": 55.0,
            "m15_ema9_len": 9,
            "m15_ema20_len": 20,
            "m15_chop_len": 14,
            "m15_min_trend_sep": 0.0,
            "max_trades_per_day": 15,
            "min_candles_between_trades": 0,
            "min_separation": 0.0,
            "chop_max_for_entry": 100.0,
            "adaptive_rr": True,
            "rr_normal": 2.0,
            "rr_trending": 3.0,
            "trend_sep_threshold": 1.0,
            "use_chop_exit": False,
            "use_ema20_exit": False,
            "min_atr": 0.2,
            "atr_stop_mult": 0.5,
            "pullback_lookback": 3,
            "use_htf_filter": False,
            "hf_session_start": 10,
            "hf_session_end": 21,
            # === v1.4 trigger-quality filters (all no-ops by default) ===
            # Gate the candle that fires the entry on its own quality:
            # body size, close location, 3/12-bar momentum, extension from
            # EMA9/EMA50 and an ATR ceiling. Derived from the label study in
            # research/entry_lab.py.
            "hf_min_body_ratio": 0.0,
            "hf_max_body_ratio": 1.0,
            "hf_min_close_pos": 0.0,
            "hf_max_close_pos": 1.0,
            "hf_min_ret3": 0.0,
            "hf_min_ret12": 0.0,
            "hf_max_atr": 1e9,
            "hf_min_dist_ema9": 1.616,
            "hf_max_dist_ema50": 1e9,
            "hf_side_filter": "both",
            "hf_use_atr_stop": False,
        }
    elif strategy_name == "ema9_20_chop_v14":
        # === v1.4 "high-accuracy" profile ==============================
        # Same M15-confirm / M5-execute engine as v1.3, but:
        #   * a FIXED 1:2 R:R (no adaptive 1:3), and
        #   * two trigger-quality filters that raise the hit rate:
        #       - the close must be at least $1.62 beyond EMA9 in the
        #         trade direction (the move has actually started), and
        #       - but never more than $3.85 beyond EMA50 (do not chase an
        #         over-extended move).
        # Tuned on the first 7 trading days of Nov 2026 only.
        # Result: ~55% win rate at 1:2 on the tuning window AND on the
        # 14 held-out days, at ~1.5 trades/day (the accuracy/frequency
        # trade-off is quantified in research/frontier_v14b.py).
        v13 = get_strategy_config("ema9_20_chop", settings)
        return {
            **v13,
            "name": "EMA9_20_CHOP_Scalp_Gold_M5_v14",
            "strategy_type": "ema9_20_chop",   # same engine, different profile
            "adaptive_rr": False,
            "risk_reward": 2.0,
            "hf_min_dist_ema9": 1.616,
            "hf_max_dist_ema50": 3.847,
            "hf_max_close_pos": 1.0,
        }
    elif strategy_name == "ema_rsi_pullback":
        # === v2.0 "EMA/RSI pullback" scalper ============================
        # The 60%+ hit-rate family. A 1:2 R:R CANNOT produce a 60% win rate
        # (P(+2R before -1R) = 1/3 for a driftless process), so this profile
        # deliberately uses a SUB-1:1 target: a $10 stop with a $6 target
        # (R:R = 0.6). At a ~65% hit rate that is positive expectancy.
        #
        # Rules (M5 execution, no look-ahead):
        #   LONG  : close > EMA200, RSI dipped to <=50 in the last bar,
        #           RSI now rising, candle closes bullish
        #   SHORT : the mirror image
        # Entry fills at the NEXT bar's open (ask for longs, bid for shorts).
        #
        # Tuned on the first 7 trading days of Nov 2026 and verified on the
        # 14 held-out days; see research/lab2_*.py for the full study.
        return {
            **base_config,
            "name": "EMA_RSI_Pullback_Scalp_Gold_M5",
            "strategy_type": "ema_rsi_pullback",
            "active_families": ["rsi_pb"],
            "trend_len": 200,
            "rsi_len": 14,
            "rsi_buy": 50.0,
            "rsi_sell": 50.0,
            "lookback": 1,
            "strict_trend": False,
            "side_filter": "both",
            "stop_distance": 10.0,
            "risk_reward": 0.6,
            "adaptive_rr": False,
            "atr_stop_mult": 0.0,
            "max_sl_distance": 15.0,
            "min_sl_distance": 4.0,
            "session_start": 0,
            "session_end": 24,
            "max_trades_per_day": 20,
            "min_candles_between_trades": 0,
            "max_consecutive_losses": 8,
            "fixed_lot": 0.01,
        }
    else:
        raise ValueError(f"Unknown strategy: {strategy_name}")


def run_backtest_mode(args) -> None:
    """Run historical backtest."""
    debug_log_path = args.debug_log
    if args.debug and not debug_log_path:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        debug_log_path = f"logs/{args.strategy}_{timestamp}_debug.log"
    configure_logging(debug=args.debug, log_file=debug_log_path)
    logger = get_logger("cli")
    
    print("=" * 60)
    print("GOLD LAB - Historical Backtest")
    print("=" * 60)
    
    # Load settings
    settings = load_settings(args.config)
    
    # Get strategy config based on selected strategy
    strategy_config = get_strategy_config(args.strategy, settings)
    
    config = {
        "strategy": strategy_config,
        "debug": args.debug,
    }
    
    # Parse dates
    start_date = None
    end_date = None
    if args.start:
        start_date = datetime.fromisoformat(args.start)
    if args.end:
        end_date = datetime.fromisoformat(args.end)
    
    # Run backtest
    print(f"Symbol: {settings.simulation.symbol}")
    print(f"Timeframe: M5")
    print(f"Initial Balance: ${settings.simulation.initial_balance:,.2f}")
    print(f"Risk per Trade: {settings.risk.risk_per_trade_pct}%")
    print(f"Period: {start_date or 'earliest'} to {end_date or 'latest'}")
    print(f"Speed: {args.speed}")
    print("-" * 60)
    
    def progress(current, total):
        pct = (current / total) * 100
        print(f"\rProgress: {current}/{total} ({pct:.1f}%)", end="", flush=True)
    
    result = run_backtest(
        config=config,
        start_date=start_date,
        end_date=end_date,
        speed=args.speed,
        config_path=args.config,
    )
    
    print("\n" + "=" * 60)
    print("BACKTEST RESULTS")
    print("=" * 60)
    print(f"Initial Balance:    ${result.initial_balance:,.2f}")
    print(f"Final Equity:       ${result.final_balance:,.2f}")
    print(f"Total Return:       {result.total_return_pct:+.2f}%")
    print(f"Total Trades:       {result.total_trades}")
    print(f"Winning Trades:     {result.winning_trades}")
    print(f"Losing Trades:      {result.losing_trades}")
    print(f"Win Rate:           {result.win_rate:.1f}%")
    print(f"Profit Factor:      {result.profit_factor:.2f}")
    print(f"Avg Win:            ${result.avg_win:.2f} ({result.avg_win_pips:.1f} pips)")
    print(f"Avg Loss:           ${result.avg_loss:.2f} ({result.avg_loss_pips:.1f} pips)")
    print(f"Max Consec Wins:    {result.max_consecutive_wins}")
    print(f"Max Consec Losses:  {result.max_consecutive_losses}")
    print(f"Max Drawdown:       {result.max_drawdown_pct:.2f}% (${result.max_drawdown_usd:.2f})")
    print(f"Sharpe Ratio:       {result.sharpe_ratio:.2f}")
    print(f"Sortino Ratio:      {result.sortino_ratio:.2f}")
    print(f"Calmar Ratio:       {result.calmar_ratio:.2f}")
    print("=" * 60)
    
    # Save results
    if args.output:
        save_result(result, args.output)
        print(f"Results saved to: {args.output}")
    
    # Show recent trades
    if result.trades:
        print("\nRecent Trades:")
        print("-" * 100)
        print(f"{'Time':<20} {'Side':<6} {'Entry':>10} {'Exit':>10} {'Size':>6} {'PnL':>10} {'Pips':>8} {'Reason':<15}")
        print("-" * 100)
        for trade in result.trades[-20:]:
            print(f"{trade.entry_time.strftime('%Y-%m-%d %H:%M'):<20} {trade.side:<6} "
                  f"{trade.entry_price:>10.2f} {trade.exit_price:>10.2f} {trade.size:>6.2f} "
                  f"${trade.net_pnl:>+9.2f} {trade.pnl_pips:>+7.1f} {trade.exit_reason:<15}")


def run_paper_mode(args) -> None:
    """Run paper trading (requires live price feed)."""
    print("=" * 60)
    print("GOLD LAB - Paper Trading")
    print("=" * 60)
    print("NOTE: This requires a live price feed implementation.")
    print("Connect your MT5/WebSocket/REST feed to broker.on_price_update()")
    print("=" * 60)
    
    settings = load_settings(args.config)
    
    # Initialize components
    event_engine = EventEngine(live_mode=True)
    portfolio = Portfolio(initial_balance=settings.simulation.initial_balance)
    risk_manager = RiskManager(settings.risk)
    position_sizer = FixedRiskSizer(settings.risk)
    
    # Strategy
    strategy_config = get_strategy_config(args.strategy, settings)
    
    if args.strategy == "ema_chop":
        from strategies.ema_chop_strategy import create_ema_chop_strategy
        strategy = create_ema_chop_strategy(event_engine, portfolio, strategy_config)
    elif args.strategy == "support_resistance":
        from strategies.support_resistance_strategy import create_support_resistance_strategy
        strategy = create_support_resistance_strategy(event_engine, portfolio, strategy_config)
    elif args.strategy == "vwap_mean_reversion":
        from strategies.vwap_strategy import create_vwap_strategy
        strategy = create_vwap_strategy(event_engine, portfolio, strategy_config)
    else:
        raise ValueError(f"Unknown strategy: {args.strategy}")
    
    # Paper broker
    broker_config = {
        "symbol": settings.simulation.symbol,
        "commission_per_lot": settings.simulation.commission_per_lot,
        "risk_per_trade_pct": settings.risk.risk_per_trade_pct,
        "spread": {},
        "slippage": {},
    }
    
    broker = create_paper_broker(portfolio, event_engine, risk_manager, position_sizer, broker_config)
    broker.set_strategy(strategy)
    
    # Set up callbacks for UI
    def on_trade_open(trade):
        print(f"[TRADE OPEN] {trade.side} {trade.size} lots @ {trade.entry_price:.2f} | SL: {trade.stop_loss:.2f} TP: {trade.take_profit:.2f}")
    
    def on_trade_close(trade):
        print(f"[TRADE CLOSE] {trade.side} @ {trade.exit_price:.2f} | PnL: ${trade.net_pnl:+.2f} ({trade.exit_reason})")
    
    def on_price_update(bid, ask):
        print(f"\rPrice: Bid={bid:.2f} Ask={ask:.2f} Spread={ask-bid:.2f} | Equity: ${portfolio.equity:.2f}", end="", flush=True)
    
    broker.set_trade_callbacks(on_trade_open, on_trade_close)
    broker.set_price_callback(on_price_update)
    
    # Start
    broker.start()
    
    print("\nPaper broker running. Press Ctrl+C to stop.")
    print("Waiting for price feed... (implement your feed to call broker.on_price_update(bid, ask))")
    
    try:
        # This is where you'd connect your live feed
        # Example: MT5 feed, WebSocket, REST polling
        while True:
            import time
            time.sleep(1)
    except KeyboardInterrupt:
        print("\n\nShutting down...")
        broker.stop()
        
        # Print summary
        summary = broker.get_account_summary()
        print(f"\nFinal Equity: ${summary['equity']:.2f}")
        print(f"Total Trades: {summary['total_trades']}")
        print(f"Open Trades: {summary['open_trades']}")


def run_analyze_mode(args) -> None:
    """Analyze saved backtest results."""
    print("=" * 60)
    print("GOLD LAB - Results Analysis")
    print("=" * 60)
    
    result = load_result(args.input)
    
    print(f"Strategy: {result.strategy_name}")
    print(f"Period: {result.start_date} to {result.end_date}")
    print(f"Initial: ${result.initial_balance:,.2f} -> Final: ${result.final_balance:,.2f}")
    print(f"Return: {result.total_return_pct:+.2f}%")
    print(f"Trades: {result.total_trades} (Win: {result.winning_trades}, Loss: {result.losing_trades})")
    print(f"Win Rate: {result.win_rate:.1f}%")
    print(f"Profit Factor: {result.profit_factor:.2f}")
    print(f"Max DD: {result.max_drawdown_pct:.2f}%")
    print(f"Sharpe: {result.sharpe_ratio:.2f}")
    
    if args.trades:
        print("\nAll Trades:")
        print("-" * 120)
        print(f"{'#':>3} {'Time':<20} {'Side':<6} {'Entry':>10} {'Exit':>10} {'Size':>6} {'PnL':>10} {'Pips':>8} {'Dur':>5} {'Reason':<15}")
        print("-" * 120)
        for i, trade in enumerate(result.trades):
            print(f"{i+1:>3} {trade.entry_time.strftime('%Y-%m-%d %H:%M'):<20} {trade.side:<6} "
                  f"{trade.entry_price:>10.2f} {trade.exit_price:>10.2f} {trade.size:>6.2f} "
                  f"${trade.net_pnl:>+9.2f} {trade.pnl_pips:>+7.1f} {trade.duration_minutes:>5}m {trade.exit_reason:<15}")


def run_optimize_mode(args) -> None:
    """Parameter optimization (placeholder)."""
    print("=" * 60)
    print("GOLD LAB - Parameter Optimization")
    print("=" * 60)
    print("Not yet implemented. Use walk-forward analysis in backtest/")
    print("=" * 60)


def main():
    parser = argparse.ArgumentParser(description="GOLD LAB - XAU/USD Algo Research System")
    subparsers = parser.add_subparsers(dest="command", help="Commands")
    
    # Backtest command
    bt_parser = subparsers.add_parser("backtest", help="Run historical backtest")
    bt_parser.add_argument("--config", "-c", default="GOLD_LAB/config/settings.yaml", help="Config file")
    bt_parser.add_argument("--start", "-s", help="Start date (YYYY-MM-DD)")
    bt_parser.add_argument("--end", "-e", help="End date (YYYY-MM-DD)")
    bt_parser.add_argument("--speed", default="max", choices=["1x", "10x", "100x", "1000x", "max"], help="Replay speed")
    bt_parser.add_argument("--output", "-o", help="Output results file")
    bt_parser.add_argument("--strategy", default="ema_chop", choices=["ema_chop", "support_resistance", "vwap_mean_reversion", "ema9_20_chop", "ema9_20_chop_v14", "ema_rsi_pullback"], help="Strategy to test")
    bt_parser.add_argument("--debug", action="store_true", help="Enable debug console output")
    bt_parser.add_argument("--debug-log", help="Write full debug trace to file")
    
    # Paper trading command
    paper_parser = subparsers.add_parser("paper", help="Run paper trading")
    paper_parser.add_argument("--config", "-c", default="GOLD_LAB/config/settings.yaml", help="Config file")
    paper_parser.add_argument("--strategy", default="ema_chop", choices=["ema_chop", "support_resistance", "vwap_mean_reversion"], help="Strategy to use")
    
    # Analyze command
    analyze_parser = subparsers.add_parser("analyze", help="Analyze backtest results")
    analyze_parser.add_argument("input", help="Results file to analyze")
    analyze_parser.add_argument("--trades", "-t", action="store_true", help="Show all trades")
    
    # Optimize command
    opt_parser = subparsers.add_parser("optimize", help="Parameter optimization")
    opt_parser.add_argument("--config", "-c", default="GOLD_LAB/config/settings.yaml", help="Config file")
    
    args = parser.parse_args()
    
    if args.command == "backtest":
        run_backtest_mode(args)
    elif args.command == "paper":
        run_paper_mode(args)
    elif args.command == "analyze":
        run_analyze_mode(args)
    elif args.command == "optimize":
        run_optimize_mode(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()