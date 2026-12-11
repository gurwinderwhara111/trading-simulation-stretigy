note: this si bit old and diffrent  and u just modifyt this for gold ignore other pairs broo we onnly need to test on gold
and if neeed more data u can use this https://www.dukascopy-node.app/installation
we only need to use 3 indicatores ema 9 ema 20 chpppiness index

THE COMPLETE 3-EMA + CHOP 14 SCALPING SYSTEM MANUAL

Version: 1.0 (Pure Numerical & Algorithmic Chart Edition — Zero Clock Filters)
Target Instruments: EURUSD#, GBPUSD#, USDJPY# (XM Ultra Low or Raw/ECN Accounts)
Chart Timeframes: 15m (Structure Map) \(\rightarrow \) 5m (Signal Engine) \(\rightarrow \) 1m (Optional Entry Trigger)
Risk-to-Reward Model: Strict 1:2 Ratio (10.0-pip Stop-Loss / 20.0-pip Take-Profit)

MODULE 1: NEW SYSTEM INSTALLATION & CONFIGURATION

Follow these exact steps to deploy this setup from scratch on any clean TradingView or XM WebTrader terminal:

Step 1: Instrument Watchlist Setup

Open 3 side-by-side chart tabs (to generate 6 to 9 high-probability signals per day without forcing trades):
1. EURUSD# (Max allowed spread: 1.2 pips)
2. GBPUSD# (Max allowed spread: 1.4 pips)
3. USDJPY# (Max allowed spread: 1.4 pips)

Step 2: Indicator Installation (4 Tools Only)

Remove all default indicators (RSI, MACD, SAR, Chop Zone, Bollinger Bands). Click Indicators and add only these four:

#	Indicator Name	Inputs Tab Settings	Style Tab Settings	Mathematical Job
1	Moving Average Exponential	Length: 9, Source: Close, Offset: 0	Color: Blue, Thickness: 2px	Fast Momentum Line: Tracks immediate price velocity; acts as the entry bounce line.
2	Moving Average Exponential	Length: 20, Source: Close, Offset: 0	Color: White, Thickness: 2px	Short-Term Value Cushion: Forms the pullback zone pocket with the 9 EMA.
3	Moving Average Exponential	Length: 50, Source: Close, Offset: 0	Color: Yellow, Thickness: 2px	Intraday Institutional Anchor: Replaces VWAP; separates bullish vs. bearish bias and anchors Stop-Losses.
4	Choppiness Index	Length: 14	Plot: Blue (2px)
Upper Limit: 61.8 (Red Dashed)
Lower Limit: 38.2 (Green Dashed)	Path-Efficiency Filter (0–100): Measures whether price is moving directionally or trapped in sideways chop.


Step 3: Order Panel Configuration

1. Enable One-Click Trading with TP/SL toggled ON by default.
2. Lock default volume to your exact Lot-Size Scaling Ladder value (see Module 4).

MODULE 2: HOW TO READ THE INDICATORS (VISUAL & NUMERICAL REFERENCE)


1. Reading CHOP 14 (The Permission Switch)

CHOP 14 does not predict direction. It measures efficiency (0 = pure straight line, 100 = pure sideways box).

CHOP 14 Value	Visual Slope	Market State	System Command
>= 55.0 (Near/above Red 61.8)	Flat or rising	Sideways Chop / Compression	LOCKED — NO TRADES. Ignore all EMA crossovers.
52.0 dropping toward 38.5	Pointing sharply downward (CHOP[0] < CHOP[1])	Active Breakout & Trend	UNLOCKED — HUNT ENTRIES. Check 3-EMA alignment.
<= 38.2 (At/below Green 38.2)	Bottoming out / hooking up	Trend Exhaustion	NO NEW ENTRIES. Close open trades to lock profit.


2. Reading the 9 / 20 / 50 EMA Ribbon (The Directional Engine)

• Bullish Fan (BUY Mode): Blue (9) > White (20) > Yellow (50), all sloping UP with clear white space between lines. Price candles sit above the 9 EMA.
• Bearish Fan (SELL Mode): Yellow (50) > White (20) > Blue (9), all sloping DOWN with clear white space between lines. Price candles sit below the 9 EMA.
• Tangled / Flat (DEAD Mode): Lines touch, cross back and forth, or run horizontally within 2.0 pips of each other. System Command: NO TRADES.

MODULE 3: COMPLETE IF / ELSE DECISION-MAKING ALGORITHM

Execute this logic sequentially from Gate 1 to Gate 5 on every setup. If any gate evaluates to FALSE, abort immediately.

GATE 1: TRANSACTION COST & 15m SPACE CHECK

• IF Current Spread <= 1.2 pips (for EURUSD#) AND 15m chart shows >= 20.0 pips of clear space before the next obvious swing high/low:
	• \(\rightarrow \) PROCEED TO GATE 2.
• ELSE:
	• \(\rightarrow \) ACTION: SKIP PAIR. Switch to the next pair on your watchlist.

GATE 2: 5m CHOP 14 REGIME CHECK

• IF 5m CHOP 14 was previously >= 60.0 AND is currently between 38.5 and 52.0 AND sloping downward (Current CHOP < Previous CHOP):
	• \(\rightarrow \) PROCEED TO GATE 3.
• ELSE IF 5m CHOP 14 <= 38.2:
	• \(\rightarrow \) ACTION: CLOSE OPEN TRADES / DO NOT ENTER NEW TRADES.
• ELSE:
	• \(\rightarrow \) ACTION: WAIT.

GATE 3: 5m 3-EMA ALIGNMENT & DISTANCE CHECK

• IF EMA 9 > EMA 20 > EMA 50 (sloping UP) AND distance from current price to EMA 50 is <= 8.0 pips:
	• \(\rightarrow \) BIAS = BULLISH \(\rightarrow \) GO TO GATE 4A.
• ELSE IF EMA 50 > EMA 20 > EMA 9 (sloping DOWN) AND distance from current price to EMA 50 is <= 8.0 pips:
	• \(\rightarrow \) BIAS = BEARISH \(\rightarrow \) GO TO GATE 4B.
• ELSE (EMAs tangled OR price is already > 8.0 pips stretched away from EMA 50):
	• \(\rightarrow \) ACTION: DO NOT CHASE / WAIT.

GATE 4A: BULLISH TRIGGER (BUY EXECUTION)

• IF 1 to 3 small red pullback candles dip to touch the Blue (9) or White (20) EMA WITHOUT closing below the Yellow (50) EMA:
	• IF the next 5m (or 1m sniper) candle closes GREEN cleanly above the Blue (9) EMA:
		• \(\rightarrow \) EXECUTE BUY ORDER.
		• \(\rightarrow \) Set Stop-Loss (SL): 2.0 pips below Yellow (50) EMA (10.0 pips max).
		• \(\rightarrow \) Set Take-Profit (TP): 20.0 pips (1:2 Risk-to-Reward).
	• ELSE IF price closes below the Yellow (50) EMA:
		• \(\rightarrow \) CANCEL SETUP (Trend invalidated).

GATE 4B: BEARISH TRIGGER (SELL EXECUTION)

• IF 1 to 3 small green pullback candles bounce to touch the Blue (9) or White (20) EMA WITHOUT closing above the Yellow (50) EMA:
	• IF the next 5m (or 1m sniper) candle closes RED cleanly below the Blue (9) EMA:
		• \(\rightarrow \) EXECUTE SELL ORDER.
		• \(\rightarrow \) Set Stop-Loss (SL): 2.0 pips above Yellow (50) EMA (10.0 pips max).
		• \(\rightarrow \) Set Take-Profit (TP): 20.0 pips (1:2 Risk-to-Reward).
	• ELSE IF price closes above the Yellow (50) EMA:
		• \(\rightarrow \) CANCEL SETUP (Trend invalidated).

GATE 5: IN-TRADE MANAGEMENT & CIRCUIT BREAKER

• IF price hits +20.0 pips (TP):
	• \(\rightarrow \) BANK PROFIT & log trade.
• ELSE IF 5m CHOP 14 hits <= 38.2 OR a full 5m candle closes past the White (20) EMA against your trade:
	• \(\rightarrow \) CLOSE MANUALLY EARLY (locks partial gain or cuts loss before full stop-out).
• ELSE IF price hits -10.0 pips (SL):
	• \(\rightarrow \) ACCEPT LOSS (Never widen SL).
	• IF Daily Losses == 2:
		• \(\rightarrow \) HARD STOP: CLOSE TERMINAL FOR 24 HOURS.

MODULE 4: NUMERICAL EXPECTANCY & LOT-SIZE SCALING LADDER

All calculations below lock risk at 2.0% per trade (10.0-pip SL) with a 1:2 Risk-to-Reward (20.0-pip TP, netting 18.9 pips after a 1.1-pip spread). Break-even win rate = 34.6%.

1. Lot-Size Scaling Table ($200 \(\rightarrow \) $1,000)

Step up lot size only when your account balance reaches the next $50 milestone:

Account Balance	2% Risk (10 Pips)	Lot Size	Net Win (18.9 Pips)	Daily Avg (8 Trades @ 50% WR)	20-Day Monthly Projection
$200	$4.00	0.04 lots	+$7.56	+$14.24 / day	+$284.80
$250	$5.00	0.05 lots	+$9.45	+$17.80 / day	+$356.00
$300	$6.00	0.06 lots	+$11.34	+$21.36 / day	+$427.20
$400	$8.00	0.08 lots	+$15.12	+$28.48 / day	+$569.60
$500	$10.00	0.10 lots	+$18.90	+$35.60 / day	+$712.00
$1,000	$20.00	0.20 lots	+$37.80	+$71.20 / day	+$1,424.00


2. Operator Training & Graduation Protocol (For Any New Trader)

1. Stage 1 (Trades 1–50 — Demo Verification): Run on demo at 0.04 lots ($200 simulated balance). Log every trade (Date, Pair, CHOP Entry, SL/TP, Result, Rule Pass/Fail).
2. Stage 2 (Graduation Gate): Advance to live funds only if Win Rate >= 48% over 50 trades AND Rule Compliance >= 95% (zero moved Stop-Losses, zero trades taken with CHOP > 55).
3. Stage 3 (Live Execution): Start live at $200 (0.04 lots) and follow the scaling ladder strictly.
If you'd like, I can:
Export this entire manual as a downloadable .docx (Word) or .pdf file so you can hand it directly to someone or keep it on your desktopGenerate a visual flowchart diagram of the Gate 1 → Gate 5 IF / ELSE decision tree for quick visual reference


The Choppiness Index (CHOP) is a volatility and path-efficiency indicator that tells you one simple thing: whether the market is moving in a clean trend or stuck bouncing sideways in a range.
It does not tell you whether to buy or sell—it only measures market energy and directionality on a fixed scale from 0 to 100.

1. The Simple Real-World Analogy

Imagine two runners over 14 minutes:
• Runner A (Trending Market): Runs straight forward from point A to point B. Almost 100% of their energy went into forward distance. CHOP drops low (toward 0–38.2).
• Runner B (Choppy Market): Sprints 50 meters forward, runs 50 meters backward, and repeats that 10 times inside a tiny box. They burned massive energy, yet ended up right where they started. CHOP shoots high (toward 61.8–100).

2. How the Math Works (Behind the Scenes)

Over your chosen lookback period (standard is 14 candles), CHOP compares two numbers:
1. Total Candle Movement: The sum of every single candle's high-to-low range (ATR(1)) across the last 14 candles.
2. Net Box Size: The distance from the single Highest High to the single Lowest Low across those 14 candles.
• When individual candles are large and overlapping inside a tight high-low box, the ratio explodes → CHOP rises toward 100.
• When candles stack cleanly one after another to expand the high-low range, the ratio shrinks → CHOP falls toward 0.

3. How to Read the Levels (0 to 100 Scale)

Because CHOP is built around Fibonacci ratios (61.8 and 38.2), every reading falls into one of four clear states:

CHOP Reading	What It Means	How You Use It
Above 61.8	Heavy Chop / Coiled Spring	Price is trapped in a tight sideways range. Energy is building up for a breakout, do not trade yet.
50.0 to 61.8	Transition / Early Breakout	Watch closely. When CHOP hooks sharply downward out of the >61.8 zone, a real move is starting.
38.2 to 50.0	Clean Active Trend	Price is moving efficiently in one direction. Best zone for riding momentum and EMA pullbacks.
Below 38.2	Trend Exhaustion	Price has stretched too far in a straight line without resting. Expect a pullback or reversal soon—take profit, don't open late trades.


4. The 2 Golden Rules of Using CHOP

1. Never use CHOP alone for entries: Because a drop from 65 to 45 looks identical whether the market is crashing down or rocketing up, always pair it with a directional tool (like your 9 / 20 / 50 EMAs).
2. Watch the slope (angle), not just the number: A CHOP reading of 54 while pointing straight down is a fresh breakout; a CHOP reading of 54 while pointing straight up means a trend just died and turned into sideways chop.
If you'd like, let me know:
• Which part of CHOP still feels confusing on your chart (the 61.8 / 38.2 lines, reading the up vs. down slope, or combining it with your 3 EMAs)
• Whether you want a visual diagram showing how CHOP moves during a sideways box vs. a real breakout


MASTER IF / ELSE DECISION TREE (EMA 9 + EMA 20 + CHOP 14 on 5m)


GATE 1: CHOP 14 MARKET REGIME CHECK

• IF CHOP 14 is above 55.0 (near/above the red 61.8 line) OR sloping flat/upward:
	• → ACTION: DO NOT TRADE (Sideways Chop). Ignore every EMA 9 / EMA 20 crossover on your screen.
• ELSE IF CHOP 14 is at or below 38.2 (touching/below the green line, like 29.72 in your last screenshot):
	• → ACTION: NO NEW ENTRIES (Trend Exhausted). If you are currently in a trade, CLOSE IT NOW and bank profit.
• ELSE IF CHOP 14 was previously above 55–61.8 and is now angling sharply downward between 52.0 and 38.5:
	• → STATUS: GREEN LIGHT. GOTO Gate 2.

GATE 2: EMA 9 & EMA 20 DIRECTIONAL ALIGNMENT

• IF Blue (EMA 9) is ABOVE White (EMA 20), both lines are sloping UP with clean space between them, AND price is above both lines:
	• → BIAS = BULLISH. GOTO Gate 3A (BUY Setup).
• ELSE IF Blue (EMA 9) is BELOW White (EMA 20), both lines are sloping DOWN with clean space between them, AND price is below both lines:
	• → BIAS = BEARISH. GOTO Gate 3B (SELL Setup).
• ELSE (Blue 9 and White 20 are touching, crossing back and forth, or completely flat):
	• → ACTION: WAIT. No directional momentum.

GATE 3A: BULLISH IF / ELSE ENTRY (BUY EXECUTION)

You have two valid ways to enter once Gate 1 & Gate 2 are BULLISH:
• SCENARIO 1 — Fresh Breakout Crossover:
	• IF Blue (EMA 9) just crossed above White (EMA 20) out of a CHOP > 60 squeeze AND a strong green candle closes cleanly above both lines while CHOP 14 drops below 52.0:
		• → ACTION: CLICK BUY.
• SCENARIO 2 — Trend Pullback Continuation (Safest Entry):
	• IF the trend is already active (EMA 9 > EMA 20) and 1 to 3 small red candles dip down to touch the Blue (EMA 9) or White (EMA 20) line WITHOUT closing below White (EMA 20):
		• IF the very next candle closes GREEN back above Blue (EMA 9):
			• → ACTION: CLICK BUY.
		• ELSE IF price closes below White (EMA 20):
			• → ACTION: CANCEL BUY (Momentum failed).
• ELSE (price is stretched far above EMA 9 without pulling back):
	• → ACTION: DO NOT CHASE. Wait for the dip to EMA 9.

GATE 3B: BEARISH IF / ELSE ENTRY (SELL EXECUTION)

You have two valid ways to enter once Gate 1 & Gate 2 are BEARISH:
• SCENARIO 1 — Fresh Breakdown Crossover (Like your 08:00 Gold trade):
	• IF Blue (EMA 9) just crossed below White (EMA 20) out of a CHOP > 55–60 squeeze AND a strong red candle closes cleanly below both lines while CHOP 14 plunges below 52.0:
		• → ACTION: CLICK SELL.
• SCENARIO 2 — Trend Pullback Continuation (Safest Entry):
	• IF the trend is already active (EMA 9 < EMA 20) and 1 to 3 small green candles bounce up to touch the Blue (EMA 9) or White (EMA 20) line WITHOUT closing above White (EMA 20):
		• IF the very next candle closes RED back below Blue (EMA 9):
			• → ACTION: CLICK SELL.
		• ELSE IF price closes above White (EMA 20):
			• → ACTION: CANCEL SELL (Momentum failed).
• ELSE (price is stretched far below EMA 9 without bouncing):
	• → ACTION: DO NOT CHASE. Wait for the bounce to EMA 9.

GATE 4: STOP-LOSS, TAKE-PROFIT & IN-TRADE IF / ELSE

• SET STOP-LOSS (SL — Mandatory before/at entry):
	• IF trading Gold (GOLD24-7.i#): Place SL $1.50 behind White (EMA 20) (keep total SL between $3.00 and $4.00 = $9 to $12 risk at 0.03 lots).
	• IF trading Forex (EURUSD#): Place SL 2.0 pips behind White (EMA 20) (keep total SL around 10 pips).
• SET TAKE-PROFIT (TP — 1:2 Risk-to-Reward):
	• Set TP at 2x your Stop-Loss ($6.00–$8.00 move on Gold = +$18 to +$24 at 0.03 lots; 20 pips on EURUSD#).
• WHILE IN THE TRADE (IF / ELSE EXIT OVERRIDES):
	• IF price hits your 1:2 Take-Profit: → BANK PROFIT.
	• ELSE IF CHOP 14 drops to 38.2 or lower (like 29.72 on your screen): → CLOSE MANUALLY NOW (take profit before the snap-back).
	• ELSE IF a full 5m candle closes past White (EMA 20) against your direction: → CLOSE MANUALLY NOW (exit early before full SL hits).
	• ELSE IF price hits your Stop-Loss: → ACCEPT LOSS (never widen SL). If you lose 2 trades in a row, stop trading for the day.



pine code of thse 3 indicators if u want to uset pine code but do your best


 //@version=6
indicator("EMA 9 + EMA 20 + Choppiness Index", shorttitle="EMA 9/20 + CHOP", overlay=false, format=format.price, precision=2)

//━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
// 1. EMA 9 SETTINGS
//━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

GRP9 = "EMA 9 SETTINGS"

showEMA9 = input.bool(true, "Show EMA 9", group=GRP9)
len9 = input.int(9, "Length", minval=1, group=GRP9)
src9 = input.source(close, "Source", group=GRP9)
offset9 = input.int(0, "Offset", minval=-500, maxval=500, group=GRP9)

maType9 = input.string("None", "Smoothing Type", options=["None", "SMA", "SMA + Bollinger Bands", "EMA", "SMMA (RMA)", "WMA", "VWMA"], group=GRP9)
maLength9 = input.int(14, "Smoothing Length", minval=1, group=GRP9)
bbMult9 = input.float(2.0, "BB StdDev", minval=0.001, maxval=50, step=0.5, group=GRP9)

//━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
// 2. EMA 20 SETTINGS
//━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

GRP20 = "EMA 20 SETTINGS"

showEMA20 = input.bool(true, "Show EMA 20", group=GRP20)
len20 = input.int(20, "Length", minval=1, group=GRP20)
src20 = input.source(close, "Source", group=GRP20)
offset20 = input.int(0, "Offset", minval=-500, maxval=500, group=GRP20)

maType20 = input.string("None", "Smoothing Type", options=["None", "SMA", "SMA + Bollinger Bands", "EMA", "SMMA (RMA)", "WMA", "VWMA"], group=GRP20)
maLength20 = input.int(14, "Smoothing Length", minval=1, group=GRP20)
bbMult20 = input.float(2.0, "BB StdDev", minval=0.001, maxval=50, step=0.5, group=GRP20)

//━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
// 3. CHOPPINESS INDEX SETTINGS
//━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

GRPCHOP = "CHOPPINESS INDEX SETTINGS"

showCHOP = input.bool(true, "Show CHOP", group=GRPCHOP)
chopLength = input.int(14, "Length", minval=2, group=GRPCHOP)
chopOffset = input.int(0, "Offset", minval=-500, maxval=500, group=GRPCHOP)

//━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
// 4. MOVING AVERAGE FUNCTION
//━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

ma(source, length, maType) =>
    switch maType
        "SMA" => ta.sma(source, length)
        "SMA + Bollinger Bands" => ta.sma(source, length)
        "EMA" => ta.ema(source, length)
        "SMMA (RMA)" => ta.rma(source, length)
        "WMA" => ta.wma(source, length)
        "VWMA" => ta.vwma(source, length)
        => na

//━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
// 5. EMA 9 CALCULATIONS
//━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

ema9 = ta.ema(src9, len9)

isBB9 = maType9 == "SMA + Bollinger Bands"
enableMA9 = maType9 != "None"

smoothingMA9 = enableMA9 ? ma(ema9, maLength9, maType9) : na
smoothingStDev9 = isBB9 ? ta.stdev(ema9, maLength9) * bbMult9 : na

plot(showEMA9 ? ema9 : na, title="EMA 9", color=color.blue, linewidth=2, offset=offset9, force_overlay=true)

plot(showEMA9 and enableMA9 ? smoothingMA9 : na, title="EMA 9 Smoothing MA", color=color.yellow, force_overlay=true)

bbUpper9 = plot(showEMA9 and isBB9 ? smoothingMA9 + smoothingStDev9 : na, title="EMA 9 Upper Bollinger Band", color=color.green, force_overlay=true)

bbLower9 = plot(showEMA9 and isBB9 ? smoothingMA9 - smoothingStDev9 : na, title="EMA 9 Lower Bollinger Band", color=color.green, force_overlay=true)

fill(bbUpper9, bbLower9, color=showEMA9 and isBB9 ? color.new(color.green, 90) : na, title="EMA 9 Bollinger Background")

//━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
// 6. EMA 20 CALCULATIONS
//━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

ema20 = ta.ema(src20, len20)

isBB20 = maType20 == "SMA + Bollinger Bands"
enableMA20 = maType20 != "None"

smoothingMA20 = enableMA20 ? ma(ema20, maLength20, maType20) : na
smoothingStDev20 = isBB20 ? ta.stdev(ema20, maLength20) * bbMult20 : na

plot(showEMA20 ? ema20 : na, title="EMA 20", color=color.orange, linewidth=2, offset=offset20, force_overlay=true)

plot(showEMA20 and enableMA20 ? smoothingMA20 : na, title="EMA 20 Smoothing MA", color=color.yellow, force_overlay=true)

bbUpper20 = plot(showEMA20 and isBB20 ? smoothingMA20 + smoothingStDev20 : na, title="EMA 20 Upper Bollinger Band", color=color.green, force_overlay=true)

bbLower20 = plot(showEMA20 and isBB20 ? smoothingMA20 - smoothingStDev20 : na, title="EMA 20 Lower Bollinger Band", color=color.green, force_overlay=true)

fill(bbUpper20, bbLower20, color=showEMA20 and isBB20 ? color.new(color.green, 90) : na, title="EMA 20 Bollinger Background")

//━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
// 7. CHOPPINESS INDEX CALCULATION
//━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

trSum = math.sum(ta.atr(1), chopLength)

priceRange = ta.highest(high, chopLength) - ta.lowest(low, chopLength)

ci = priceRange > 0 ? 100 * math.log10(trSum / priceRange) / math.log10(chopLength) : na

//━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
// 8. CHOPPINESS INDEX PLOT AND LEVELS
//━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

plot(showCHOP ? ci : na, title="CHOP", color=#2962FF, linewidth=2, offset=chopOffset)

upperBand = hline(61.8, "Upper Band", color=#787B86, linestyle=hline.style_dashed)

hline(50, "Middle Band", color=color.new(#787B86, 50))

lowerBand = hline(38.2, "Lower Band", color=#787B86, linestyle=hline.style_dashed)

fill(upperBand, lowerBand, color=color.rgb(33, 150, 243, 90), title="CHOP Background")
