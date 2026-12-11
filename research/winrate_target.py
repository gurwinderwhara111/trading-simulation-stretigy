"""Search for a v1.3 configuration that reaches >=50% win rate at a 1:2 R:R.

TUNING WINDOW: the first 7 trading days only (2026-11-02 .. 2026-11-10).
The rest of November is used only for the final out-of-sample validation.

Phase 1: seeded random search over the existing v1.3 knobs.
Phase 2: coordinate-descent refinement around the best candidates.

Usage:
    python research/winrate_target.py random 1500
    python research/winrate_target.py refine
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

SETTINGS_PATH = "GOLD_LAB/config/settings.yaml"

# ---- the tuning window: first 7 trading days --------------------------
TUNE_START = datetime(2026, 11, 2, 0, 0)
TUNE_END = datetime(2026, 11, 10, 23, 59)
N_TUNE_DAYS = 7

# ---- the whole month (validation only) -------------------------------
FULL_START = datetime(2026, 11, 2, 0, 0)
FULL_END = datetime(2026, 11, 30, 23, 59)

# ---- search space -----------------------------------------------------
SPACE: dict[str, list] = {
    "hf_entry_style": ["m15_combo", "m15_breakout", "momentum", "pullback"],
    "hf_session_start": [8, 9, 10, 11, 12, 13, 14],
    "hf_session_end": [16, 17, 18, 19, 20, 21, 22],
    "max_sl_distance": [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0],
    "atr_stop_mult": [0.2, 0.3, 0.5, 0.8, 1.0, 1.5],
    "sl_buffer_ema20": [0.0, 0.2, 0.5, 1.0, 1.5],
    "chop_max_for_entry": [35, 40, 45, 50, 55, 60, 70, 85, 100],
    "min_separation": [0.0, 0.1, 0.2, 0.3, 0.5, 0.8],
    "min_atr": [0.0, 0.1, 0.2, 0.3, 0.5, 0.8],
    "stretch_threshold": [0.5, 1.0, 2.0, 3.0, 5.0, 8.0],
    "pullback_lookback": [1, 2, 3, 4, 6],
    "use_htf_filter": [False, True],
    "m15_confirm_mode": ["trend", "both", "chop"],
    "m15_confirm_chop_max": [40, 50, 60, 70, 100],
    "m15_min_trend_sep": [0.0, 0.3, 0.5, 1.0],
    "min_candles_between_trades": [0, 1, 2, 3, 5],
}

# knobs that are fixed for this search
FIXED = {
    "adaptive_rr": False,       # hard 1:2
    "risk_reward": 2.0,
    "use_m15_confirm": True,     # M15 confirms, M5 executes
    "fixed_lot": 0.01,
    "max_trades_per_day": 15,
}

_SETTINGS = load_settings(SETTINGS_PATH)
_BASE = get_strategy_config("ema9_20_chop", _SETTINGS)


def evaluate(overrides: dict, window: str = "tune") -> dict:
    """Run one config over the requested window and summarise it."""
    cfg = dict(_BASE)
    cfg.update(FIXED)
    cfg.update(overrides)
    if cfg["hf_session_start"] >= cfg["hf_session_end"]:
        return {"invalid": True}
    start, end = (TUNE_START, TUNE_END) if window == "tune" else (FULL_START, FULL_END)
    try:
        res = run_backtest(config={"strategy": cfg}, speed="max",
                           config_path=SETTINGS_PATH, start_date=start, end_date=end)
    except Exception as exc:  # pragma: no cover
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
        "daily": {k: round(v, 2) for k, v in sorted(days.items())},
    }


def objective(m: dict) -> float:
    """Rank configs: win rate first, but penalise thin / inactive samples."""
    if m.get("invalid"):
        return -1e9
    if m["trades"] < 40:
        return -1e9
    score = m["win_rate"]
    score += 4.0 * min(m["trades"], 80) / 80.0          # reward trade count
    score -= 4.0 * max(0, N_TUNE_DAYS - m["active_days"])  # reward coverage
    score += 0.05 * m["ret"]                             # small edge bonus
    return score


def sample(rng: random.Random) -> dict:
    cfg = {k: rng.choice(v) for k, v in SPACE.items()}
    if cfg["hf_session_start"] >= cfg["hf_session_end"]:
        cfg["hf_session_end"] = min(22, cfg["hf_session_start"] + 2)
    return cfg


def show(tag: str, m: dict, cfg: dict) -> None:
    print(f"[{tag}] trades={m['trades']:>3} days={m['active_days']} "
          f"avg/d={m['avg_per_day']:>5.1f} max={m['max_per_day']:>2} "
          f"win={m['win_rate']:>5.1f}% PF={m['pf']:>4.2f} ret={m['ret']:>7.2f}% "
          f"DD={m['dd']:>5.2f}%", flush=True)
    print("      " + json.dumps(cfg, sort_keys=True), flush=True)


def cmd_random(n: int) -> None:
    rng = random.Random(20261111)
    rows = []
    best = []
    for i in range(n):
        cfg = sample(rng)
        m = evaluate(cfg)
        rows.append({"cfg": cfg, "m": m, "obj": objective(m)})
        if m.get("invalid"):
            continue
        best.append((objective(m), cfg, m))
        if (i + 1) % 100 == 0:
            best.sort(key=lambda x: -x[0])
            print(f"--- {i+1}/{n} runs | best obj={best[0][0]:.2f} "
                  f"win={best[0][2]['win_rate']:.1f}% trades={best[0][2]['trades']}", flush=True)
    best.sort(key=lambda x: -x[0])
    out = ROOT / "research" / f"winrate_random_{n}.json"
    out.write_text(json.dumps([{"cfg": c, "m": m} for _, c, m in best[:200]], indent=2))
    print(f"\n=== TOP 15 of {n} random configs (7-day window) ===")
    for obj, cfg, m in best[:15]:
        show(f"obj={obj:.2f}", m, cfg)
    print(f"\nsaved -> {out}")


def cmd_refine() -> None:
    """Coordinate descent from the best random-search configs."""
    src = sorted((ROOT / "research").glob("winrate_random_*.json"))[-1]
    seeds = json.loads(src.read_text())
    print(f"refining from {src.name} ({len(seeds)} seeds)")

    seen = set()
    results = []
    for si, seed in enumerate(seeds[:25]):
        cfg = dict(seed["cfg"])
        cur = evaluate(cfg)
        cur_obj = objective(cur)
        improved = True
        rounds = 0
        while improved and rounds < 4:
            improved = False
            rounds += 1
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
        key = json.dumps(cfg, sort_keys=True)
        if key not in seen:
            seen.add(key)
            results.append((cur_obj, cfg, cur))
        print(f"seed {si}: obj={cur_obj:.2f} win={cur['win_rate']:.1f}% trades={cur['trades']}", flush=True)

    results.sort(key=lambda x: -x[0])
    out = ROOT / "research" / "winrate_refined.json"
    out.write_text(json.dumps([{"cfg": c, "m": m} for _, c, m in results], indent=2))
    print(f"\n=== TOP 15 refined (7-day window) ===")
    for obj, cfg, m in results[:15]:
        show(f"obj={obj:.2f}", m, cfg)
    print(f"\nsaved -> {out}")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "random"
    if cmd == "random":
        cmd_random(int(sys.argv[2]) if len(sys.argv) > 2 else 1200)
    elif cmd == "refine":
        cmd_refine()
    else:
        raise SystemExit(f"unknown command {cmd}")
