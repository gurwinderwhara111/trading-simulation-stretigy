"""Frequency-vs-profitability frontier at correct 0.03-lot sizing."""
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
SETTINGS = "research/sweepcfg/settings.yaml"
settings = load_settings(SETTINGS)
base = get_strategy_config("ema9_20_chop", settings)

# name, session, chop_max, htf, rr, style
configs = [
    ("loose-all",      (8, 22),  100.0, False, (1.5, 2.0), "pullback"),
    ("chop55-wide",    (8, 22),   55.0, True,  (1.5, 2.0), "pullback"),
    ("chop50-wide",    (8, 22),   50.0, True,  (1.5, 2.0), "pullback"),
    ("chop50-12_22",   (12, 22),  50.0, True,  (1.5, 2.0), "pullback"),
    ("chop50-12_18",   (12, 18),  50.0, True,  (1.5, 2.0), "pullback"),
    ("chop48-12_18",   (12, 18),  48.0, True,  (1.5, 2.0), "pullback"),
    ("chop45-12_18",   (12, 18),  45.0, True,  (1.5, 2.0), "pullback"),
    ("chop50-12_18-2R",(12, 18),  50.0, True,  (2.0, 3.0), "pullback"),
    ("chop45-12_18-2R",(12, 18),  45.0, True,  (2.0, 3.0), "pullback"),
    ("chop50-13_17-2R",(13, 17),  50.0, True,  (2.0, 3.0), "pullback"),
]

rows = []
for name, session, chop, htf, rr, style in configs:
    p = {
        "hf_entry_style": style,
        "rr_normal": rr[0], "rr_trending": rr[1],
        "atr_stop_mult": 0.5, "use_htf_filter": htf,
        "chop_max_for_entry": chop, "min_separation": 0.0,
        "min_atr": 0.2, "stretch_threshold": 5.0,
        "hf_session_start": session[0], "hf_session_end": session[1],
        "max_trades_per_day": 15, "min_candles_between_trades": 0,
        "daily_loss_limit": 1000,
    }
    cfg = dict(base); cfg.update(p)
    res = run_backtest(config={"strategy": cfg}, speed="max", config_path=SETTINGS)
    days = Counter(t.entry_time.date().isoformat() for t in res.trades)
    active = len(days)
    gross = sum(t.gross_pnl for t in res.trades)
    net = sum(t.net_pnl for t in res.trades)
    rows.append(dict(
        name=name, trades=res.total_trades, active=active,
        avg=res.total_trades / max(1, active),
        maxd=max(days.values()) if days else 0,
        win=res.win_rate, ret=res.total_return_pct, pf=res.profit_factor,
        dd=res.max_drawdown_pct, gross=gross, net=net,
    ))

hdr = (f"{'config':>16} {'trades':>6} {'act':>4} {'avg/d':>5} {'max':>4} "
       f"{'win%':>5} {'ret%':>8} {'PF':>5} {'DD%':>7} {'$gross':>9} {'$net':>9}")
print(hdr); print("-" * len(hdr))
for r in rows:
    print(f"{r['name']:>16} {r['trades']:>6} {r['active']:>4} {r['avg']:>5.1f} "
          f"{r['maxd']:>4} {r['win']:>5.1f} {r['ret']:>8.2f} {r['pf']:>5.2f} "
          f"{r['dd']:>7.2f} {r['gross']:>9.2f} {r['net']:>9.2f}")
