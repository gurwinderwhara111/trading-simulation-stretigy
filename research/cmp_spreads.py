"""Spread sensitivity for every shipped GOLD LAB profile.

Runs the full month against the raw feed (avg spread $0.51) and the
tightened-spread reconstructions ($0.30, $0.20).

Usage: python research/cmp_spreads.py
"""

import logging
import shutil
import sys
from collections import Counter
from pathlib import Path

ROOT = Path("/workspaces/trading-simulation-stretigy")
sys.path.insert(0, str(ROOT / "GOLD_LAB"))

from config.settings import load_settings  # noqa: E402
from core.debug_logger import configure_logging  # noqa: E402
from backtest.backtest_runner import run_backtest  # noqa: E402
from main import get_strategy_config  # noqa: E402

configure_logging(debug=False)
logging.getLogger("goldlab").setLevel(logging.WARNING)

DATASETS = [
    ("raw $0.51", "GOLD_LAB/config/settings.yaml"),
    ("$0.30", "GOLD_LAB/config/spread30/settings.yaml"),
    ("$0.20", "GOLD_LAB/config/spread20/settings.yaml"),
]
PROFILES = ["ema9_20_chop", "ema9_20_chop_v14"]

for profile in PROFILES:
    print(f"\n=== {profile} ===")
    for label, path in DATASETS:
        if "spread" in path:
            shutil.copy("GOLD_LAB/config/risk.yaml", Path(path).parent / "risk.yaml")
        s = load_settings(path)
        cfg = get_strategy_config(profile, s)
        r = run_backtest(config={"strategy": cfg}, speed="max", config_path=path)
        d = Counter(t.entry_time.date().isoformat() for t in r.trades)
        print(f"{label:>10}: trades={r.total_trades:>4} "
              f"avg/day={r.total_trades/max(1,len(d)):>5.1f} "
              f"max/day={max(d.values()):>2} win={r.win_rate:>4.1f}% "
              f"PF={r.profit_factor:.2f} return={r.total_return_pct:>+6.2f}% "
              f"final=${r.final_balance:>7.2f} maxDD={r.max_drawdown_pct:>5.2f}%")
