"""Evaluate final candidate configs across all spread scenarios."""
import sys
import logging
from collections import Counter
from pathlib import Path

ROOT = Path("/workspaces/trading-simulation-stretigy")
sys.path.insert(0, str(ROOT / "GOLD_LAB"))

from config.settings import load_settings
from core.debug_logger import configure_logging
from backtest.backtest_runner import run_backtest
from main import get_strategy_config

configure_logging(debug=False)
logging.getLogger("goldlab").setLevel(logging.WARNING)

DATASETS = [
    ("raw $0.51", "GOLD_LAB/config/settings.yaml"),
    ("$0.30", "GOLD_LAB/config/spread30/settings.yaml"),
    ("$0.20", "GOLD_LAB/config/spread20/settings.yaml"),
]
CANDIDATES = {
    "A 10-21 2/3 sl5 lb3 sep0": dict(sess=(10, 21), rr=(2.0, 3.0), sl=5.0, lb=3, sep=0.0),
    "B 10-21 1.5/2 sl4 lb3 sep0": dict(sess=(10, 21), rr=(1.5, 2.0), sl=4.0, lb=3, sep=0.0),
    "C 12-21 1.5/2 sl4 lb3 sep0": dict(sess=(12, 21), rr=(1.5, 2.0), sl=4.0, lb=3, sep=0.0),
    "D 12-20 2/3 sl5 lb3 sep0": dict(sess=(12, 20), rr=(2.0, 3.0), sl=5.0, lb=3, sep=0.0),
    "E 10-21 2/3 sl4 lb3 sep0": dict(sess=(10, 21), rr=(2.0, 3.0), sl=4.0, lb=3, sep=0.0),
    "F 12-20 2/3 sl5 lb3 sep.5": dict(sess=(12, 20), rr=(2.0, 3.0), sl=5.0, lb=3, sep=0.5),
}

for label, path in DATASETS:
    settings = load_settings(path)
    base = get_strategy_config("ema9_20_chop", settings)
    print(f"\n########## {label} ##########")
    hdr = (f"{'candidate':>26} {'trades':>6} {'act':>4} {'avg/d':>5} {'max':>4} "
           f"{'win%':>5} {'ret%':>8} {'PF':>5} {'DD%':>7}")
    print(hdr); print("-" * len(hdr))
    for name, c in CANDIDATES.items():
        cfg = dict(base)
        cfg.update({
            "fixed_lot": 0.01,
            "hf_session_start": c["sess"][0], "hf_session_end": c["sess"][1],
            "rr_normal": c["rr"][0], "rr_trending": c["rr"][1],
            "max_sl_distance": c["sl"], "pullback_lookback": c["lb"],
            "m15_min_trend_sep": c["sep"],
        })
        res = run_backtest(config={"strategy": cfg}, speed="max", config_path=path)
        days = Counter(t.entry_time.date().isoformat() for t in res.trades)
        print(f"{name:>26} {res.total_trades:>6} {len(days):>4} "
              f"{res.total_trades/max(1,len(days)):>5.1f} "
              f"{(max(days.values()) if days else 0):>4} {res.win_rate:>5.1f} "
              f"{res.total_return_pct:>8.2f} {res.profit_factor:>5.2f} "
              f"{res.max_drawdown_pct:>7.2f}")
