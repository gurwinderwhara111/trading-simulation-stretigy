#!/usr/bin/env python3
"""
Side-by-side comparison report for all GOLD LAB strategies.

Runs on already-produced backtest result JSON files, so the backtests can be
executed in parallel first and then compared here.

Usage:
    python generate_comparison_report.py
Writes:
    results/comparison_nov_2026.md
"""

from __future__ import annotations

import json
from collections import defaultdict
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Dict, List

RESULTS = [
    ("v1.0 EMA+CHOP", "results/cmp_v10_ema_chop.json"),
    ("v1.1 S/R+EMA200", "results/cmp_v11_sr.json"),
    ("v1.2 VWAP MR", "results/cmp_v12_vwap.json"),
    ("v1.3 EMA9/20+CHOP MTF", "results/cmp_v13_ema9_20.json"),
    ("v1.4 EMA9/20 MTF high-accuracy", "results/cmp_v14_ema9_20.json"),
]

OUT_MD = Path("results/comparison_nov_2026.md")


def load(path: str) -> Dict[str, Any]:
    with open(path, "r") as f:
        return json.load(f)


def daily_stats(result: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    """Per-day trade count, wins, losses and P&L, keyed by entry date."""
    days: Dict[str, Dict[str, Any]] = defaultdict(
        lambda: {"trades": 0, "wins": 0, "losses": 0, "pnl": 0.0}
    )
    for t in result.get("trades", []):
        date = t["entry_time"][:10]
        d = days[date]
        d["trades"] += 1
        d["pnl"] += t["net_pnl"]
        if t["net_pnl"] > 0:
            d["wins"] += 1
        else:
            d["losses"] += 1
    return dict(days)


def aggregate(result: Dict[str, Any]) -> Dict[str, Any]:
    trades = result.get("trades", [])
    gross_profit = sum(t["net_pnl"] for t in trades if t["net_pnl"] > 0)
    gross_loss = abs(sum(t["net_pnl"] for t in trades if t["net_pnl"] < 0))
    per_day = daily_stats(result)
    active_days = len(per_day)
    green_days = sum(1 for d in per_day.values() if d["pnl"] > 0)
    red_days = sum(1 for d in per_day.values() if d["pnl"] < 0)
    flat_days = active_days - green_days - red_days
    best = max(per_day.items(), key=lambda kv: kv[1]["pnl"], default=(None, {"pnl": 0.0}))
    worst = min(per_day.items(), key=lambda kv: kv[1]["pnl"], default=(None, {"pnl": 0.0}))
    return {
        "final": result.get("final_balance", 0.0),
        "return_pct": result.get("total_return_pct", 0.0),
        "trades": len(trades),
        "wins": result.get("winning_trades", 0),
        "losses": result.get("losing_trades", 0),
        "win_rate": result.get("win_rate", 0.0),
        "pf": (gross_profit / gross_loss) if gross_loss > 0 else float("inf"),
        "max_dd": result.get("max_drawdown_pct", 0.0),
        "sharpe": result.get("sharpe_ratio", 0.0),
        "active_days": active_days,
        "green_days": green_days,
        "red_days": red_days,
        "flat_days": flat_days,
        "day_win_rate": (green_days / active_days * 100.0) if active_days else 0.0,
        "best_day": best,
        "worst_day": worst,
        "avg_trade": (sum(t["net_pnl"] for t in trades) / len(trades)) if trades else 0.0,
    }


def fmt_usd(v: float) -> str:
    return f"{v:+.2f}"


def main() -> None:
    data = [(name, load(path)) for name, path in RESULTS]
    aggs = [(name, aggregate(res), res) for name, res in data]

    lines: List[str] = []
    add = lines.append

    start = data[0][1].get("start_date", "")[:10]
    end = data[0][1].get("end_date", "")[:10]
    initial = data[0][1].get("initial_balance", 1000.0)

    # Full calendar of weekdays in the replay window (skips Sat/Sun).
    start_d = date.fromisoformat(start)
    end_d = date.fromisoformat(end)
    all_days = []
    cursor = start_d
    while cursor <= end_d:
        if cursor.weekday() < 5:
            all_days.append(cursor.isoformat())
        cursor += timedelta(days=1)
    per_strategy_days = {name: daily_stats(res) for name, _, res in aggs}

    add("# GOLD LAB — Strategy Side-by-Side Report")
    add("")
    add(f"- **Instrument:** XAU/USD, M5")
    add(f"- **Period:** {start} → {end} (Nov 2026)")
    add(f"- **Account:** ${initial:,.2f}, fixed lot sizing per strategy (v1.3/v1.4 MTF use 0.01, others 0.03), "
        f"$1/tick, $7/lot/side commission")
    add(f"- **Execution:** bid/ask spread + slippage + partial fills, no look-ahead")
    add("")

    # ---------- Overall scorecard ----------
    add("## 1. Overall scorecard")
    add("")
    add("| Rank | Strategy | Return | Final | Trades | Win % | PF | Max DD | Sharpe | Green days | Day win % |")
    add("|-----:|----------|-------:|------:|-------:|------:|---:|-------:|-------:|-----------:|----------:|")
    ranked = sorted(aggs, key=lambda x: x[1]["return_pct"], reverse=True)
    for rank, (name, a, _) in enumerate(ranked, 1):
        pf = "∞" if a["pf"] == float("inf") else f"{a['pf']:.2f}"
        add(
            f"| {rank} | **{name}** | {a['return_pct']:+.2f}% | ${a['final']:,.2f} | "
            f"{a['trades']} | {a['win_rate']:.1f}% | {pf} | {a['max_dd']:.2f}% | "
            f"{a['sharpe']:.2f} | {a['green_days']}/{a['active_days']} | {a['day_win_rate']:.0f}% |"
        )
    add("")

    # ---------- Best-by-metric ----------
    add("## 2. Best strategy by metric")
    add("")
    metrics = [
        ("Highest total return", lambda a: a["return_pct"]),
        ("Highest win rate", lambda a: a["win_rate"]),
        ("Highest profit factor", lambda a: a["pf"]),
        ("Smallest max drawdown", lambda a: -a["max_dd"]),
        ("Best Sharpe", lambda a: a["sharpe"]),
        ("Best day win rate", lambda a: a["day_win_rate"]),
        ("Best average trade", lambda a: a["avg_trade"]),
    ]
    for label, key in metrics:
        name, a, _ = max(aggs, key=lambda x: key(x[1]))
        if label == "Highest profit factor":
            val = "∞" if a["pf"] == float("inf") else f"{a['pf']:.2f}"
        elif label == "Smallest max drawdown":
            val = f"{a['max_dd']:.2f}%"
        elif label == "Best average trade":
            val = f"${a['avg_trade']:+.2f}"
        elif label == "Best Sharpe":
            val = f"{a['sharpe']:.2f}"
        elif "rate" in label.lower():
            val = f"{key(a):.1f}%"
        else:
            val = f"{a['return_pct']:+.2f}%"
        add(f"- **{label}:** {name} ({val})")
    add("")

    # ---------- Bad-day behaviour ----------
    add("## 3. Bad-day behaviour (red days)")
    add("")
    add("| Strategy | Red days | Worst day | Worst P&L | Avg red-day P&L | Longest losing streak |")
    add("|----------|---------:|-----------|----------:|----------------:|----------------------:|")
    for name, a, _ in sorted(aggs, key=lambda x: x[1]["return_pct"], reverse=True):
        red = {d: v["pnl"] for d, v in per_strategy_days[name].items() if v["pnl"] < 0}
        worst_day = min(red, key=red.get) if red else "—"
        worst_pnl = red[worst_day] if red else 0.0
        avg_red = (sum(red.values()) / len(red)) if red else 0.0
        # longest consecutive run of red days
        streak = best_streak = 0
        for d in sorted(per_strategy_days[name]):
            if per_strategy_days[name][d]["pnl"] < 0:
                streak += 1
                best_streak = max(best_streak, streak)
            else:
                streak = 0
        add(
            f"| **{name}** | {len(red)} | {worst_day} | ${fmt_usd(worst_pnl)} | "
            f"${fmt_usd(avg_red)} | {best_streak} day(s) |"
        )
    add("")

    # ---------- Daily side-by-side ----------
    add("## 4. Per-day P&L side by side (every weekday)")
    add("")
    add("Cells show `net P&L / trades`. Bold marks the best strategy on days where more than one traded. `—` = no trade.")
    add("")
    header = "| Date | " + " | ".join(name for name, _, _ in aggs) + " | Best of day |"
    sep = "|------|" + "|".join(["-" * 18 for _ in aggs]) + "|-------------|"
    add(header)
    add(sep)

    day_winner_count: Dict[str, int] = defaultdict(int)
    for day in all_days:
        day_pnls = {}
        for name, _, res in aggs:
            d = per_strategy_days[name].get(day)
            if d and d["trades"]:
                day_pnls[name] = d["pnl"]
        best_name = None
        if day_pnls:
            best_name, best_pnl = max(day_pnls.items(), key=lambda kv: kv[1])
        pretty = []
        for name, _, _ in aggs:
            d = per_strategy_days[name].get(day)
            if d and d["trades"]:
                txt = f"{fmt_usd(d['pnl'])} / {d['trades']}t"
                if name == best_name and len(day_pnls) > 1:
                    txt = f"**{txt}**"
                pretty.append(txt)
            else:
                pretty.append("—")
        if not day_pnls:
            best_label = "—"
        elif len(day_pnls) > 1:
            day_winner_count[best_name] += 1
            best_label = f"{best_name.split()[0]} ({fmt_usd(day_pnls[best_name])})"
        else:
            best_label = f"only {best_name.split()[0]}"
        add(f"| {day} | " + " | ".join(pretty) + f" | {best_label} |")
    add("")

    # ---------- Daily winner tally ----------
    add("## 5. Which strategy wins the most days")
    add("")
    add("| Strategy | Active days | Green | Red | Day win % | Days top earner* | Net P&L |")
    add("|----------|------------:|------:|----:|----------:|-----------------:|--------:|")
    total_contested = sum(day_winner_count.values())
    for name, a, _ in sorted(aggs, key=lambda x: x[1]["return_pct"], reverse=True):
        won = day_winner_count.get(name, 0)
        add(
            f"| **{name}** | {a['active_days']} | {a['green_days']} | {a['red_days']} | "
            f"{a['day_win_rate']:.0f}% | {won}/{total_contested} | "
            f"${a['final'] - initial:+.2f} |"
        )
    add("")
    add("*A strategy can only be “top earner” on days where at least two strategies traded.")
    add("")

    # ---------- Per-strategy daily detail ----------
    add("## 6. Each strategy's day-by-day results")
    add("")
    for name, a, res in aggs:
        pf_text = "∞" if a["pf"] == float("inf") else f"{a['pf']:.2f}"
        add(f"### {name}")
        add("")
        add(
            f"Net {a['return_pct']:+.2f}% (${a['final']:,.2f}) · {a['trades']} trades · "
            f"win {a['win_rate']:.1f}% · PF {pf_text}"
        )
        add("")
        add("| Date | Trades | Wins | Losses | Day win % | P&L |")
        add("|------|-------:|-----:|-------:|----------:|----:|")
        for day_key in sorted(per_strategy_days[name].keys()):
            d = per_strategy_days[name][day_key]
            wr = d["wins"] / d["trades"] * 100.0 if d["trades"] else 0.0
            add(f"| {day_key} | {d['trades']} | {d['wins']} | {d['losses']} | {wr:.0f}% | ${fmt_usd(d['pnl'])} |")
        add(f"| **Best day** |  |  |  |  | **{a['best_day'][0]} ${fmt_usd(a['best_day'][1]['pnl'])}** |")
        add(f"| **Worst day** |  |  |  |  | **{a['worst_day'][0]} ${fmt_usd(a['worst_day'][1]['pnl'])}** |")
        add("")

    # ---------- Trade list ----------
    add("## 7. All trades")
    add("")
    add("| Strategy | Entry | Exit | Side | Size | Entry px | Exit px | P&L | Reason |")
    add("|----------|-------|------|------|-----:|---------:|--------:|----:|--------|")
    for name, _, res in aggs:
        for t in sorted(res.get("trades", []), key=lambda x: x["entry_time"]):
            add(
                f"| {name.split()[0]} | {t['entry_time'][:16].replace('T', ' ')} | "
                f"{t['exit_time'][:16].replace('T', ' ')} | {t['side']} | {t['size']:.2f} | "
                f"{t['entry_price']:.2f} | {t['exit_price']:.2f} | ${fmt_usd(t['net_pnl'])} | {t['exit_reason']} |"
            )
    add("")

    # ---------- Verdict ----------
    best_name, best_a, _ = ranked[0]
    best_pf = "∞" if best_a["pf"] == float("inf") else f"{best_a['pf']:.2f}"
    add("## 8. Verdict")
    add("")
    add(f"**Best overall in Nov 2026: {best_name}** — "
        f"{best_a['return_pct']:+.2f}% (${best_a['final']:,.2f}), "
        f"{best_a['win_rate']:.1f}% win rate, PF {best_pf}, "
        f"max DD {best_a['max_dd']:.2f}%, green {best_a['green_days']}/{best_a['active_days']} active days.")
    add("")
    most_days = max(aggs, key=lambda x: day_winner_count.get(x[0], 0))
    top_wins = day_winner_count.get(most_days[0], 0)
    tied = [n for n, a, _ in aggs if day_winner_count.get(n, 0) == top_wins]
    if len(tied) > 1:
        add(f"**Most often the day's top earner:** tie — {', '.join(tied)} were each best on "
            f"{top_wins} of {total_contested} days where 2+ strategies traded.")
    else:
        add(f"**Most often the day's top earner:** {most_days[0]} — best on "
            f"{top_wins} of {total_contested} days where 2+ strategies traded.")
    add("")
    add("Ranking is relative: a strategy can be the day's 'best' on a losing day if it lost less "
        "than the others. It does **not** replace the overall return / win-rate ranking above.")
    add("")
    add("")
    losers = [n for n, a, _ in aggs if a["return_pct"] < 0]
    if losers:
        add(f"**Lost money:** {', '.join(losers)} — these need logic/tuning work, not just execution fixes.")
        add("")

    report = "\n".join(lines) + "\n"
    OUT_MD.parent.mkdir(parents=True, exist_ok=True)
    OUT_MD.write_text(report)

    # ---------- CSV export ----------
    import csv
    csv_path = OUT_MD.with_name("daily_comparison_nov_2026.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        header = ["date"]
        for name, _, _ in aggs:
            header += [f"{name} pnl", f"{name} trades", f"{name} wins"]
        header += ["best_strategy", "best_pnl"]
        writer.writerow(header)
        for day in all_days:
            row = [day]
            day_pnls = {}
            for name, _, _ in aggs:
                d = per_strategy_days[name].get(day)
                if d and d["trades"]:
                    row += [round(d["pnl"], 2), d["trades"], d["wins"]]
                    day_pnls[name] = d["pnl"]
                else:
                    row += ["", 0, 0]
            if day_pnls:
                best = max(day_pnls.items(), key=lambda kv: kv[1])
                row += [best[0], round(best[1], 2)]
            else:
                row += ["", ""]
            writer.writerow(row)
    print(f"[written] {OUT_MD}")
    print(f"[written] {csv_path}")


if __name__ == "__main__":
    main()
