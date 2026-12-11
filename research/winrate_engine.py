"""Engine-level search for a >=50% win rate at 1:2 R:R, tuned on the first 7 days.

Unlike research/entry_lab.py (bar-level labels) this runs the REAL event-driven
engine: bid/ask fills, spread, slippage, partial fills, one position at a time
and the production risk limits.

  python research/winrate_engine.py random 800
  python research/winrate_engine.py refine
  python research/winrate_engine.py report <json>
"""

from __future__ import annotations

import json
import logging
import random
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

ROOT = Path("/workspaces/trading-simulation-stretigy")
sys.path.insert(0, str(ROOT / "GOLD_LAB"))

from config.settings import load_settings  # noqa: E402
from core.debug_logger import configure_logging  # noqa: E402
from backtest.backtest_runner import run_backtest  # noqa: E402
from main import get_strategy_config  # noqa: E402

configure_logging(debug=False)
logging.getLogger("goldlab").setLevel(logging.ERROR)

SETTINGS = "GOLD_LAB/config/settings.yaml"
TUNE = (datetime(2026, 11, 2, 0, 0), datetime(2026, 11, 10, 23, 59))
OOS = (datetime(2026, 11, 11, 0, 0), datetime(2026, 11, 30, 23, 59))
FULL = (datetime(2026, 11, 2, 0, 0), datetime(2026, 11, 30, 23, 59))
N_TUNE_DAYS = 7

BASE = get_strategy_config("ema9_20_chop", load_settings(SETTINGS))

FIXED = {
    "adaptive_rr": False,        # hard 1:2 R:R
    "risk_reward": 2.0,
    "use_m15_confirm": True,      # M15 confirms, M5 executes
    "fixed_lot": 0.01,
    "max_trades_per_day": 15,
}

SPACE = {
    "hf_entry_style": ["m15_combo", "m15_breakout", "momentum", "pullback"],
    "hf_session_start": [8, 9, 10, 11, 12],
    "hf_session_end": [19, 20, 21, 22],
    "hf_min_body_ratio": [0.0, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8],
    "hf_max_body_ratio": [1.0, 0.95, 0.9],
    "hf_min_close_pos": [0.0, 0.3, 0.5, 0.7],
    "hf_max_close_pos": [1.0, 0.9, 0.8, 0.7],
    "hf_min_ret3": [0.0, 0.1, 0.3, 0.5, 0.8],
    "hf_min_ret12": [0.0, 0.2, 0.5, 1.0, 1.5],
    "hf_max_atr": [1e9, 2.0, 3.0, 4.0, 6.0],
    "hf_min_dist_ema9": [0.0, 0.5, 1.0, 1.5],
    "hf_max_dist_ema50": [1e9, 3.0, 5.0, 8.0, 12.0],
    "hf_use_atr_stop": [False, True],
    "atr_stop_mult": [0.5, 1.0, 1.5, 2.0],
    "max_sl_distance": [3.0, 4.0, 5.0, 6.0],
    "chop_max_for_entry": [45.0, 55.0, 70.0, 100.0],
    "min_candles_between_trades": [0, 1, 2],
    "pullback_lookback": [2, 3, 4],
    "stretch_threshold": [2.0, 5.0, 100.0],
    "m15_min_trend_sep": [0.0, 0.5, 1.0],
}


def evaluate(overrides: dict, window=TUNE) -> dict:
    cfg = dict(BASE)
    cfg.update(FIXED)
    cfg.update(overrides)
    if cfg["hf_session_start"] >= cfg["hf_session_end"]:
        return {"invalid": True}
    try:
        res = run_backtest(config={"strategy": cfg}, speed="max", config_path=SETTINGS,
                           start_date=window[0], end_date=window[1])
    except Exception as exc:
        return {"invalid": True, "error": str(exc)}
    days = Counter(t.entry_time.date().isoformat() for t in res.trades)
    n_days = len(days)
    trades = res.total_trades
    return {
        "invalid": False,
        "trades": trades,
        "active_days": n_days,
        "avg_per_day": trades / n_days if n_days else 0.0,
        "max_per_day": max(days.values()) if days else 0,
        "win_rate": res.win_rate,
        "pf": res.profit_factor,
        "ret": res.total_return_pct,
        "dd": res.max_drawdown_pct,
        "final": res.final_balance,
        "exits": dict(Counter(t.exit_reason for t in res.trades)),
    }


def objective(m: dict, min_per_day: float = 10.0) -> float:
    """Soft objective: win rate first, with pressure to keep trading often.

    A hard filter (>=10/day AND every day active) gives the random search no
    gradient, so the frequency requirement is expressed as a bonus and the
    hard filter is applied when the results are ranked.
    """
    if m.get("invalid"):
        return -1e9
    score = m["win_rate"]
    score += 4.0 * min(m["avg_per_day"], min_per_day) / min_per_day
    score -= 6.0 * max(0, N_TUNE_DAYS - m["active_days"])
    score += 0.02 * m["ret"]
    return score


def qualifies(m: dict, min_per_day: float = 10.0) -> bool:
    return (not m.get("invalid") and m["active_days"] >= N_TUNE_DAYS
            and m["avg_per_day"] >= min_per_day)


def sample(rng: random.Random) -> dict:
    cfg = {k: rng.choice(v) for k, v in SPACE.items()}
    if cfg["hf_session_start"] >= cfg["hf_session_end"]:
        cfg["hf_session_end"] = min(22, cfg["hf_session_start"] + 2)
    return cfg


def show(tag: str, m: dict, cfg: dict):
    print(f"[{tag}] trades={m['trades']:>3} days={m['active_days']} "
          f"avg/d={m['avg_per_day']:>5.1f} max={m['max_per_day']:>2} "
          f"win={m['win_rate']:>5.1f}% PF={m['pf']:>4.2f} ret={m['ret']:>7.2f}% "
          f"DD={m['dd']:>5.2f}%", flush=True)
    print("      " + json.dumps(cfg, sort_keys=True), flush=True)


def cmd_random(n: int):
    rng = random.Random(20261111)
    rows = []
    for i in range(n):
        cfg = sample(rng)
        m = evaluate(cfg)
        rows.append({"cfg": cfg, "m": m, "obj": objective(m)})
        if (i + 1) % 100 == 0:
            good = [r for r in rows if r["obj"] > -1e8]
            best = max(good, key=lambda r: r["obj"]) if good else None
            print(f"--- {i+1}/{n} | qualifying: {len(good)}"
                  + (f" | best win={best['m']['win_rate']:.1f}% "
                     f"avg/d={best['m']['avg_per_day']:.1f}" if best else ""), flush=True)
    rows.sort(key=lambda r: -r["obj"])
    out = ROOT / "research" / f"engine_random_{n}.json"
    out.write_text(json.dumps([{"cfg": r["cfg"], "m": r["m"]} for r in rows[:150]], indent=2))
    qual = [r for r in rows if qualifies(r["m"])]
    qual.sort(key=lambda r: -r["m"]["win_rate"])
    print(f"\n=== TOP 15 engine configs (7-day window, >=10 trades/day) ===")
    for r in qual[:15]:
        show(f"win={r['m']['win_rate']:.1f}", r["m"], r["cfg"])
    print(f"qualifying configs: {len(qual)} / {n}")
    print(f"saved -> {out}")


def cmd_refine():
    src = sorted((ROOT / "research").glob("engine_random_*.json"))[-1]
    seeds = json.loads(src.read_text())
    print(f"refining from {src.name}")
    results = []
    seen = set()
    for si, seed in enumerate(seeds[:15]):
        cfg = dict(seed["cfg"])
        cur = evaluate(cfg)
        cur_obj = objective(cur)
        for _ in range(3):
            improved = False
            for key, values in SPACE.items():
                for v in values:
                    if cfg.get(key) == v:
                        continue
                    trial = dict(cfg)
                    trial[key] = v
                    if trial["hf_session_start"] >= trial["hf_session_end"]:
                        continue
                    m = evaluate(trial)
                    o = objective(m)
                    if o > cur_obj + 1e-9:
                        cfg, cur, cur_obj = trial, m, o
                        improved = True
            if not improved:
                break
        key = json.dumps(cfg, sort_keys=True)
        if key not in seen:
            seen.add(key)
            results.append((cur_obj, cfg, cur))
        print(f"seed {si}: obj={cur_obj:.2f} win={cur['win_rate']:.1f}% "
              f"avg/d={cur['avg_per_day']:.1f}", flush=True)
    results.sort(key=lambda r: -r[0])
    out = ROOT / "research" / "engine_refined.json"
    out.write_text(json.dumps([{"cfg": c, "m": m} for _, c, m in results], indent=2))
    qual = [r for r in results if qualifies(r[2])]
    qual.sort(key=lambda r: -r[2]["win_rate"])
    print("\n=== TOP 15 refined (>=10 trades/day) ===")
    for obj, cfg, m in qual[:15]:
        show(f"win={m['win_rate']:.1f}", m, cfg)
    print(f"qualifying: {len(qual)} / {len(results)}")
    print(f"saved -> {out}")


def cmd_report(path: str):
    rows = json.loads(Path(path).read_text())
    print(f"{'win7':>6} {'t/d7':>5} {'ret7':>7} | {'win14':>6} {'t/d14':>6} {'ret14':>7} "
          f"{'winALL':>7} {'t/dALL':>6} {'retALL':>7} {'PF':>5} {'DD':>6}")
    for r in rows:
        cfg = r["cfg"]
        m7 = r["m"]
        m14 = evaluate(cfg, OOS)
        mall = evaluate(cfg, FULL)
        print(f"{m7['win_rate']:>6.1f} {m7['avg_per_day']:>5.1f} {m7['ret']:>7.2f} | "
              f"{m14['win_rate']:>6.1f} {m14['avg_per_day']:>6.1f} {m14['ret']:>7.2f} "
              f"{mall['win_rate']:>7.1f} {mall['avg_per_day']:>6.1f} {mall['ret']:>7.2f} "
              f"{mall['pf']:>5.2f} {mall['dd']:>6.2f}", flush=True)
        print("      " + json.dumps(cfg, sort_keys=True), flush=True)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "random":
        cmd_random(int(sys.argv[2]) if len(sys.argv) > 2 else 800)
    elif cmd == "refine":
        cmd_refine()
    elif cmd == "report":
        cmd_report(sys.argv[2])
    else:
        raise SystemExit(f"unknown command {cmd}")
