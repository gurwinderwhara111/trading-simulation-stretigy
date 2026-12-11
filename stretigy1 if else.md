
ASTER IF / ELSE DECISION TREE (EMA 9 + EMA 20 + CHOP 14 on 5m)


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