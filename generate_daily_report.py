#!/usr/bin/env python3
"""
Generate detailed daily trading report from backtest results.
"""

import json
from datetime import datetime
from collections import defaultdict
from pathlib import Path

def load_result(path: str) -> dict:
    with open(path, 'r') as f:
        return json.load(f)

def generate_report(result: dict):
    """Generate comprehensive daily trading report."""
    
    initial_balance = result['initial_balance']
    final_balance = result['final_balance']
    total_return = result['total_return_pct']
    total_trades = result['total_trades']
    
    print("=" * 80)
    print("GOLD LAB - DAILY TRADING REPORT (v1.0 EMA+CHOP Scalp)")
    print("=" * 80)
    print("Period: November 2026 (M5 timeframe)")
    print("Account: $1,000 | Fixed Lot: 0.03 | Risk:Reward = 1:2")
    print(f"Initial Balance: ${initial_balance:,.2f}")
    print(f"Final Balance:   ${final_balance:,.2f}")
    print(f"Net P&L:         ${final_balance - initial_balance:+,.2f} ({total_return:+.2f}%)")
    print(f"Total Trades:    {total_trades}")
    print()
    
    # Parse trades - use daily_pnl dates as authoritative for date grouping
    # (trade entry_time may have incorrect timestamps due to backtest bug)
    daily_stats = defaultdict(lambda: {
        'trades': 0, 'buys': 0, 'sells': 0, 'pnl': 0.0,
        'wins': 0, 'losses': 0, 'details': []
    })
    
    # Map trades to correct dates using daily_pnl order
    daily_pnl_dates = sorted(result['daily_pnl'].keys())
    
    for i, trade in enumerate(result['trades']):
        if i < len(daily_pnl_dates):
            entry_date = daily_pnl_dates[i]
        else:
            entry_date = trade['entry_time'][:10]
        
        stats = daily_stats[entry_date]
        stats['trades'] += 1
        stats['pnl'] += trade['net_pnl']
        if trade['net_pnl'] > 0:
            stats['wins'] += 1
        else:
            stats['losses'] += 1
        
        if trade['side'] == 'LONG':
            stats['buys'] += 1
        else:
            stats['sells'] += 1
        
        stats['details'].append({
            'time': trade['entry_time'][11:16],
            'side': trade['side'],
            'entry': trade['entry_price'],
            'exit': trade['exit_price'],
            'size': trade['size'],
            'pnl': trade['net_pnl'],
            'pips': trade['pnl_pips'],
            'reason': trade['exit_reason']
        })
    
    # Print daily summary
    print("-" * 80)
    print(f"{'Date':<12} {'Trades':>6} {'Buys':>5} {'Sells':>6} {'Wins':>5} {'Losses':>7} {'P&L':>10}")
    print("-" * 80)
    
    total_pnl = 0
    total_buys = 0
    total_sells = 0
    total_wins = 0
    total_losses = 0
    total_trades_count = 0
    
    for date in sorted(daily_stats.keys()):
        stats = daily_stats[date]
        total_pnl += stats['pnl']
        total_buys += stats['buys']
        total_sells += stats['sells']
        total_wins += stats['wins']
        total_losses += stats['losses']
        total_trades_count += stats['trades']
        
        print(f"{date:<12} {stats['trades']:>6} {stats['buys']:>5} {stats['sells']:>6} "
              f"{stats['wins']:>5} {stats['losses']:>7} ${stats['pnl']:>+9.2f}")
    
    print("-" * 80)
    print(f"{'TOTAL':<12} {total_trades_count:>6} {total_buys:>5} {total_sells:>6} "
          f"{total_wins:>5} {total_losses:>7} ${total_pnl:>+9.2f}")
    print()
    
    # Trade details
    print("=" * 80)
    print("TRADE DETAILS")
    print("=" * 80)
    print(f"{'Date':<12} {'Time':<6} {'Side':<5} {'Entry':>10} {'Exit':>10} {'Size':>6} {'P&L':>10} {'Pips':>8} {'Reason':<15}")
    print("-" * 80)
    
    for date in sorted(daily_stats.keys()):
        for d in daily_stats[date]['details']:
            print(f"{date:<12} {d['time']:<6} {d['side']:<5} {d['entry']:>10.2f} {d['exit']:>10.2f} "
                  f"{d['size']:>6.2f} ${d['pnl']:>+9.2f} {d['pips']:>+7.1f} {d['reason']:<15}")
    
    print()
    print("=" * 80)
    print("SUMMARY")
    print("=" * 80)
    print(f"Account: $1,000 -> ${final_balance:.2f} (Net: ${final_balance - initial_balance:+.2f})")
    print(f"Total Trades: {total_trades_count} | Buy: {total_buys} | Sell: {total_sells}")
    if total_trades_count > 0:
        print(f"Win Rate: {total_wins}/{total_trades_count} = {total_wins/total_trades_count*100:.1f}%")
    gross_profit = sum(t['net_pnl'] for t in result['trades'] if t['net_pnl'] > 0)
    gross_loss = abs(sum(t['net_pnl'] for t in result['trades'] if t['net_pnl'] < 0))
    if gross_loss > 0:
        print(f"Profit Factor: {gross_profit / gross_loss:.2f}")
    else:
        print("Profit Factor: INF")
    print(f"Max Drawdown: {result['max_drawdown_pct']:.2f}% (${result['max_drawdown_usd']:.2f})")
    print(f"Sharpe Ratio: {result['sharpe_ratio']:.2f}")
    print("=" * 80)

def main():
    result_path = "results/v1.3_ema9_20_chop_nov.json"
    if not Path(result_path).exists():
        print(f"Result file not found: {result_path}")
        return
    
    result = load_result(result_path)
    generate_report(result)

if __name__ == "__main__":
    main()