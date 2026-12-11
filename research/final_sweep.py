"""Final re-tune against the fixed M15 breakout logic (production risk limits)."""
import shutil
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
CFG = ROOT / "GOLD_LAB" / "config"
SPREADS = {"raw": None, "s20": CFG / "spread20" / "settings.yaml"}
SESSIONS = [(12, 20), (12, 21), (11, 21), (10, 21)]
RRS = [(1.0, 1.5), (1.5, 2.0), (2.0, 3.0)]
SLS = [4.0, 5.0]
LBS = [3, 5]
SEPS = [0.0, 0.5]

rows = []
for sname, src in SPREADS.items():
    base_settings = (CFG / "settings.yaml") if src is None else src
    for sess in SESSIONS:
        for rr in RRS:
            for sl in SLS:
                for lb in LBS:
                    for sep in SEPS:
                        d = CFG / f"fs_{sname}_{sess[0]}{sess[1]}_{rr[0]}_{sl}_{lb}_{sep}"
                        d.mkdir(parents=True, exist_ok=True)
                        shutil.copy(base_settings, d / "settings.yaml")
                        (d / "risk.yaml").write_text("""risk_per_trade_pct: 0.5
daily_loss_limit_pct: 5.0
max_positions: 3
max_open_risk_pct: 5.0
max_consecutive_losses: 8
max_drawdown_pct: 20.0
max_lot_size: 10.0
min_lot_size: 0.01
lot_step: 0.01
trading_sessions: ["London", "NewYork", "Overlap"]
news_filter_enabled: false
news_impact_threshold: "high"
sizer_type: "fixed_lot"
sizer_params:
  fixed_lots: 0.01
""")
                        rel = f"GOLD_LAB/config/{d.name}/settings.yaml"
                        settings = load_settings(rel)
                        cfg = get_strategy_config("ema9_20_chop", settings)
                        cfg["fixed_lot"] = 0.01
                        cfg["hf_session_start"], cfg["hf_session_end"] = sess
                        cfg["rr_normal"], cfg["rr_trending"] = rr
                        cfg["max_sl_distance"] = sl
                        cfg["pullback_lookback"] = lb
                        cfg["m15_min_trend_sep"] = sep
                        res = run_backtest(config={"strategy": cfg}, speed="max", config_path=rel)
                        days = Counter(t.entry_time.date().isoformat() for t in res.trades)
                        rows.append(dict(
                            spread=sname, sess=str(sess), rr=f"{rr[0]:.1f}/{rr[1]:.1f}",
                            sl=sl, lb=lb, sep=sep,
                            trades=res.total_trades, active=len(days),
                            avg=res.total_trades / max(1, len(days)),
                            maxd=max(days.values()) if days else 0,
                            win=res.win_rate, ret=res.total_return_pct,
                            pf=res.profit_factor, dd=res.max_drawdown_pct,
                        ))

rows.sort(key=lambda r: r["ret"], reverse=True)
hdr = (f"{'spread':>7} {'sess':>8} {'rr':>7} {'sl':>4} {'lb':>3} {'sep':>4} "
       f"{'trades':>6} {'act':>4} {'avg/d':>5} {'max':>4} {'win%':>5} {'ret%':>8} "
       f"{'PF':>5} {'DD%':>7}")
print("### top 20 by return ###")
print(hdr); print("-" * len(hdr))
for r in rows[:20]:
    print(f"{r['spread']:>7} {r['sess']:>8} {r['rr']:>7} {r['sl']:>4.0f} {r['lb']:>3} "
          f"{r['sep']:>4.1f} {r['trades']:>6} {r['active']:>4} {r['avg']:>5.1f} {r['maxd']:>4} "
          f"{r['win']:>5.1f} {r['ret']:>8.2f} {r['pf']:>5.2f} {r['dd']:>7.2f}")
print("\n### best with >=10 trades/day ###")
sel = [r for r in rows if r["avg"] >= 10]
sel.sort(key=lambda r: r["ret"], reverse=True)
for r in sel[:12]:
    print(f"{r['spread']:>7} {r['sess']:>8} {r['rr']:>7} {r['sl']:>4.0f} {r['lb']:>3} "
          f"{r['sep']:>4.1f} {r['trades']:>6} {r['active']:>4} {r['avg']:>5.1f} {r['maxd']:>4} "
          f"{r['win']:>5.1f} {r['ret']:>8.2f} {r['pf']:>5.2f} {r['dd']:>7.2f}")
print(f"\ntotal configs: {len(rows)}; >=10/day: {len(sel)}")
