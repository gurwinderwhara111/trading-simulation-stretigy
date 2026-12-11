"""Spread sensitivity: do the 10-15/day MTF configs work at realistic spreads?"""
import sys
from collections import Counter
from pathlib import Path

ROOT = Path("/workspaces/trading-simulation-stretigy")
sys.path.insert(0, str(ROOT / "GOLD_LAB"))

from config.settings import load_settings
from core.debug_logger import configure_logging
from backtest.backtest_runner import run_backtest
from main import get_strategy_config

configure_logging(debug=False)

DATASETS = [
    ("raw $0.51", "research/sweepcfg/settings.yaml"),
    ("$0.30", "GOLD_LAB/config/spread30/settings.yaml"),
    ("$0.20", "GOLD_LAB/config/spread20/settings.yaml"),
]

def cfg_for(style, session, rr, sep, lb, **extra):
    p = {
        "hf_entry_style": style,
        "use_m15_confirm": True, "m15_confirm_mode": "trend",
        "m15_min_trend_sep": sep,
        "rr_normal": rr[0], "rr_trending": rr[1],
        "atr_stop_mult": 0.5, "use_htf_filter": False,
        "chop_max_for_entry": 100.0, "min_separation": 0.0,
        "min_atr": 0.2, "stretch_threshold": 5.0,
        "pullback_lookback": lb,
        "hf_session_start": session[0], "hf_session_end": session[1],
        "max_trades_per_day": 15, "min_candles_between_trades": 0,
        "daily_loss_limit": 1000,
    }
    p.update(extra)
    return p

CONFIGS = [
    ("combo 10.3/d breakeven", cfg_for("m15_combo", (12, 20), (1.5, 2.0), 0.5, 3)),
    ("combo 8.6/d +8.6%",        cfg_for("m15_combo", (12, 20), (2.0, 3.0), 0.5, 5)),
    ("combo 10.2/d -6.3%",       cfg_for("m15_combo", (12, 20), (1.5, 2.0), 0.0, 3)),
    ("breakout 5.0/d +13.9%",    cfg_for("m15_breakout", (12, 20), (2.0, 3.0), 0.5, 3)),
    ("momentum 8-22 12/d -69%",  cfg_for("momentum", (8, 22), (1.5, 2.0), 0.5, 3)),
    ("pullback 8-22 12/d -46%",  cfg_for("pullback", (8, 22), (1.5, 2.0), 0.5, 3)),
]

for label, settings_path in DATASETS:
    settings = load_settings(settings_path)
    base = get_strategy_config("ema9_20_chop", settings)
    print(f"\n########## DATASET: {label}  ({settings_path}) ##########")
    hdr = (f"{'config':>28} {'trades':>6} {'avg/d':>5} {'max':>4} {'win%':>5} "
           f"{'ret%':>8} {'PF':>5} {'DD%':>7} {'$gross':>9} {'$net':>9}")
    print(hdr); print("-" * len(hdr))
    for name, p in CONFIGS:
        cfg = dict(base); cfg.update(p)
        res = run_backtest(config={"strategy": cfg}, speed="max",
                           config_path=settings_path)
        days = Counter(t.entry_time.date().isoformat() for t in res.trades)
        active = len(days)
        gross = sum(t.gross_pnl for t in res.trades)
        net = sum(t.net_pnl for t in res.trades)
        print(f"{name:>28} {res.total_trades:>6} {res.total_trades/max(1,active):>5.1f} "
              f"{(max(days.values()) if days else 0):>4} {res.win_rate:>5.1f} "
              f"{res.total_return_pct:>8.2f} {res.profit_factor:>5.2f} "
              f"{res.max_drawdown_pct:>7.2f} {gross:>9.2f} {net:>9.2f}")
