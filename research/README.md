# GOLD LAB — Research Notes (Nov 2026)

Scratch harnesses used to tune v1.3/v1.4. Run them from the repo root.

## Files

| Script | Purpose |
|---|---|
| `frontier_hf.py` | Maps the frequency-vs-profit frontier (limits disabled) for the HF entry styles. |
| `spread_sensitivity.py` | Runs the key configs against the raw / $0.30 / $0.20 spread datasets. |
| `cmp_spreads.py` | Spread sensitivity for the **currently shipped** v1.3 config. |
| `final_sweep.py` | The 192-config sweep behind the final v1.3 parameters. |
| `eval_candidates.py` | Side-by-side evaluation of the six final candidate configs. |
| `sweepcfg/` | Settings + a *limits-disabled* risk.yaml used to measure raw strategy edge. |

## Win-rate target (>=50% at 1:2 R:R) — the v1.4 investigation

| Script | Purpose |
|---|---|
| `signal_study.py` | Labels every M5 bar on the first 7 days with the outcome of a 1:2 trade entered at the next open. |
| `feature_scan.py` | Single-feature and paired-filter scan of the labels. |
| `entry_lab.py` | Five entry families (m5_pb, m15_pb, m15_bo, bo_retest, momentum) x 5 stop distances, labelled on the whole month. Writes `entry_lab.parquet`. |
| `stop_distance_scan.py` | Hit rate as a function of stop distance. |
| `barrier_analysis.py` | P(+kR before -S) and expectancy per family / direction. |
| `structural_stops.py` | Fixed vs ATR vs swing vs M15-bar stops, train/test split. |
| `rule_search.py` | Exhaustive threshold / pair / tree search for a >=50% hit rate. |
| `validate_rules.py` | Train (days 1-7) vs test (days 8-21) for the candidate rules. |
| `robust_scan.py` | 7,244 rules ranked by min(train hit, test hit). |
| `robust_greedy.py` | Greedy robust selection + walk-forward check of the procedure. |
| `winrate_engine.py` | The same search driven through the REAL engine (fills, spread, risk limits). |
| `frontier_v14.py` / `frontier_v14b.py` | Frequency vs win-rate vs profit frontier around the v1.4 filters. |
| `pick_v14.py` | Chooses the final v1.4 profile and re-checks it across spread scenarios. |
| `d9_sweep.py` | Sweep of the single EMA9-extension filter on the shipped v1.3 profile. |
| `hf_upgrade.py` | Can the new filters also lift the 10-15 trades/day profile? |
| `verify_final.py` | Final split (tuning window / held-out days / full month) for both profiles. |

### Shipped profiles

| Profile | CLI | Win rate | Trades/day | Return (Nov 2026) |
|---|---|---:|---:|---:|
| v1.3 MTF (adaptive 1:2-1:3) | `--strategy ema9_20_chop` | 36.0% | 9.5 | +14.65% |
| v1.4 MTF high-accuracy (fixed 1:2) | `--strategy ema9_20_chop_v14` | **55.0%** | 1.5 | +4.82% |

### Findings

1. **The 1:2 hit rate is capped near 33%.** For a driftless process,
   P(hit +2R before -1R) = 1/3. The measured base rate on this data is
   25-35% for every entry family tested.
2. **Tighter stops make it worse, not better.** Hit rate falls from 26%
   (stop $3-5) to 15% (stop $1.0) and 1.7% (stop $0.50): the $0.51 average
   spread plus M5 noise dominates a small stop.
3. **The first 7 days are a trap.** `body_ratio >= 0.88` (a decisive
   marubozu-style trigger bar) reaches 51.7% on days 1-7 but only 27.7% on
   days 8-21. Of 7,244 rules tuned on days 1-7, 13 reached >=50% in-sample
   and **none** reached even 40% out-of-sample.
4. **What survives out-of-sample** is ~40-45% at 10-20 trades/day, and an
   ATR-normalised stop (`atr_stop_mult` 1.5-2.0) with positive expectancy.
5. **A 50% win rate at 1:2 is not compatible with profitability on this
   data** unless the edge is real: 0.5 x 2R - 0.5 x 1R = +0.5R, which needs
   a strong directional edge that the label study does not find.
6. **The two goals trade off against each other.** Reaching >=50% win rate
   at 1:2 costs frequency: the v1.4 profile hits 55% at ~1.5 trades/day,
   while the 9.5 trades/day profile tops out around 36-40%.
7. **The filter that survived out-of-sample** is the EMA9 extension gate
   (`hf_min_dist_ema9 = 1.616`): the close must be at least $1.62 beyond
   EMA9 in the trade direction. It lifted the v1.3 profile from +9.61% to
   +14.65% and improved BOTH the 7-day and the 14-day halves.

## Spread datasets

`GOLD_LAB/data/spread20/` and `GOLD_LAB/data/spread30/` are copies of the
November bid feed with the ask side rebuilt at a constant $0.20 / $0.30
spread, used to test how sensitive results are to execution cost.

The raw November feed has an average close spread of **$0.51** (median
$0.517), which is wide for gold. At 0.01 lots that is ~$0.51 of spread per
round trip plus $0.14 commission — the dominant cost in a 10-trades-per-day
scalping strategy.

## Key findings (v1.3)

1. **Transaction cost sets the frequency ceiling.** Every configuration at
   >= 11 trades/day was unprofitable even at a $0.20 spread. The profitable
   band is ~8-10 trades/day.
2. **Position size drives survival under the risk limits.** At 0.03 lots a
   $5 stop risks $15/trade = 1.5% of the account, so 4 losses trip the 5%
   daily limit and the 20% drawdown halt. 0.01 lot keeps the same percentage
   edge while staying inside the limits.
3. **The M15 breakout reference must exclude the current candle.** Comparing
   the current close against the M15 bar that just closed (and therefore
   contains that candle) makes a breakout impossible to trigger.
