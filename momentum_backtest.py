import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import config
from momentum_signal import generate_all_signals, summarize_signals
from momentum_sim import MomentumSimulator


def compute_stats(trades, equity_df, initial_capital):
    if not trades:
        return {'error': 'no trades'}

    tdf = pd.DataFrame([t.to_dict() for t in trades])

    total_pnl = tdf['net_pnl'].sum()
    net_return = total_pnl / initial_capital

    # Separate long/short stats
    longs = tdf[tdf['direction'] == 'LONG']
    shorts = tdf[tdf['direction'] == 'SHORT']

    # Equity curve stats
    eq = equity_df.set_index('timestamp')['equity']
    hourly_returns = eq.pct_change().dropna()
    hourly_returns = hourly_returns.replace([np.inf, -np.inf], np.nan).dropna()
    sharpe = (hourly_returns.mean() / hourly_returns.std() * np.sqrt(8760)
              if len(hourly_returns) > 1 and hourly_returns.std() > 0 else 0)

    peak = eq.cummax()
    dd = (eq - peak) / peak
    max_dd = dd.min()

    winners = (tdf['net_pnl'] > 0).sum()
    win_rate = winners / len(tdf) * 100

    # PnL decomposition
    total_price_pnl = tdf['price_pnl'].sum()
    total_funding_pnl = tdf['funding_pnl'].sum()
    total_fees = tdf['total_fees'].sum()

    # Per-coin breakdown
    coin_stats = tdf.groupby('coin')['net_pnl'].agg(['sum', 'count', 'mean']).to_dict('index')

    # Per-direction breakdown
    dir_stats = tdf.groupby('direction')['net_pnl'].agg(['sum', 'count', 'mean']).to_dict('index')

    # Exit reasons
    exit_reasons = tdf['exit_reason'].value_counts().to_dict()

    stats = {
        'total_trades': len(tdf),
        'net_pnl': round(total_pnl, 2),
        'net_return_pct': round(net_return * 100, 2),
        'sharpe': round(sharpe, 3),
        'max_drawdown_pct': round(max_dd * 100, 2),
        'win_rate_pct': round(win_rate, 1),
        'avg_hours_held': round(tdf['hours_held'].mean(), 1),
        'avg_pnl_per_trade': round(tdf['net_pnl'].mean(), 2),
        'price_pnl': round(total_price_pnl, 2),
        'funding_pnl': round(total_funding_pnl, 2),
        'total_fees': round(total_fees, 2),
        'long_trades': len(longs),
        'long_pnl': round(longs['net_pnl'].sum(), 2) if len(longs) > 0 else 0,
        'short_trades': len(shorts),
        'short_pnl': round(shorts['net_pnl'].sum(), 2) if len(shorts) > 0 else 0,
        'exit_reasons': exit_reasons,
        'coin_breakdown': {k: {kk: round(vv, 2) for kk, vv in v.items()}
                           for k, v in coin_stats.items()},
        'direction_breakdown': {k: {kk: round(vv, 2) for kk, vv in v.items()}
                                for k, v in dir_stats.items()},
    }
    return stats


def print_stats(stats):
    print('\n' + '=' * 60)
    print('BACKTEST RESULTS — Funding Momentum')
    print('=' * 60)
    print(f'Total trades:        {stats["total_trades"]}')
    print(f'Net PnL:             ${stats["net_pnl"]:.2f}')
    print(f'Net return:          {stats["net_return_pct"]:.2f}%')
    print(f'Sharpe ratio:        {stats["sharpe"]:.3f}')
    print(f'Max drawdown:        {stats["max_drawdown_pct"]:.2f}%')
    print(f'Win rate:            {stats["win_rate_pct"]:.1f}%')
    print(f'Avg hours held:      {stats["avg_hours_held"]:.1f}')
    print(f'Avg PnL/trade:       ${stats["avg_pnl_per_trade"]:.2f}')
    print()
    print('--- PnL Decomposition ---')
    print(f'Price PnL:           ${stats["price_pnl"]:.2f}')
    print(f'Funding PnL:         ${stats["funding_pnl"]:.2f}')
    print(f'Total fees:          ${stats["total_fees"]:.2f}')
    print()
    print('--- Direction ---')
    print(f'Long trades:  {stats["long_trades"]}  PnL=${stats["long_pnl"]:.2f}')
    print(f'Short trades: {stats["short_trades"]}  PnL=${stats["short_pnl"]:.2f}')
    print()
    print('--- Exit Reasons ---')
    for reason, count in stats.get('exit_reasons', {}).items():
        print(f'  {reason}: {count}')
    print()
    print('--- Top Coins by PnL ---')
    coin_data = stats.get('coin_breakdown', {})
    sorted_coins = sorted(coin_data.items(), key=lambda x: x[1].get('sum', 0), reverse=True)
    for coin, d in sorted_coins:
        print(f'  {coin:<12} PnL=${d["sum"]:.2f}  trades={int(d["count"])}  avg=${d["mean"]:.2f}')


def generate_plots(trades, equity_df, stats, output_dir='output'):
    tdf = pd.DataFrame([t.to_dict() for t in trades])

    # 1. Equity curve
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8), height_ratios=[3, 1], sharex=True)
    eq = equity_df.set_index('timestamp')

    ax1.plot(eq.index, eq['equity'], 'b-', linewidth=1, label='Mark-to-Market')
    ax1.plot(eq.index, eq['realized_equity'], 'g--', linewidth=0.8, alpha=0.7, label='Realized')
    ax1.set_ylabel('Equity ($)')
    ax1.set_title(f'Funding Momentum — ${config.INITIAL_CAPITAL} @ {config.LEVERAGE}x Leverage')
    ax1.axhline(y=config.INITIAL_CAPITAL, color='gray', linestyle='--', alpha=0.5)
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    peak = eq['equity'].cummax()
    dd_pct = (eq['equity'] - peak) / peak * 100
    ax2.fill_between(eq.index, dd_pct, 0, color='red', alpha=0.3)
    ax2.set_ylabel('Drawdown %')
    ax2.set_xlabel('Date')
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(f'{output_dir}/equity_curve.png', dpi=150)
    plt.close()

    # 2. Trade analysis
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # PnL distribution
    ax = axes[0, 0]
    ax.hist(tdf['net_pnl'], bins=40, edgecolor='black', alpha=0.7)
    ax.axvline(x=0, color='red', linestyle='--')
    ax.set_xlabel('Net PnL ($)')
    ax.set_ylabel('Count')
    ax.set_title('Trade PnL Distribution')
    ax.grid(True, alpha=0.3)

    # Price PnL vs Funding PnL scatter
    ax = axes[0, 1]
    colors = ['green' if d == 'LONG' else 'red' for d in tdf['direction']]
    ax.scatter(tdf['price_pnl'], tdf['funding_pnl'], c=colors, alpha=0.5, s=30)
    ax.axhline(y=0, color='gray', linestyle='-', linewidth=0.5)
    ax.axvline(x=0, color='gray', linestyle='-', linewidth=0.5)
    ax.set_xlabel('Price PnL ($)')
    ax.set_ylabel('Funding PnL ($)')
    ax.set_title('Price vs Funding PnL (green=long, red=short)')
    ax.grid(True, alpha=0.3)

    # Per-coin PnL bar
    ax = axes[1, 0]
    coin_pnl = tdf.groupby('coin')['net_pnl'].sum().sort_values(ascending=True)
    colors = ['green' if v > 0 else 'red' for v in coin_pnl]
    ax.barh(range(len(coin_pnl)), coin_pnl.values, color=colors, alpha=0.7)
    ax.set_yticks(range(len(coin_pnl)))
    ax.set_yticklabels(coin_pnl.index, fontsize=8)
    ax.set_xlabel('Net PnL ($)')
    ax.set_title('PnL by Coin')
    ax.axvline(x=0, color='black', linewidth=0.5)
    ax.grid(True, alpha=0.3)

    # Holding period
    ax = axes[1, 1]
    ax.hist(tdf['hours_held'], bins=30, edgecolor='black', alpha=0.7, color='steelblue')
    ax.set_xlabel('Hours Held')
    ax.set_ylabel('Count')
    ax.set_title('Holding Period Distribution')
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(f'{output_dir}/trade_analysis.png', dpi=150)
    plt.close()
    print(f'Charts saved to {output_dir}/')


def generate_sweep_plot(sweep_results, output_dir='output'):
    if not sweep_results:
        return

    sdf = pd.DataFrame(sweep_results)
    if sdf.empty or 'net_return_pct' not in sdf.columns:
        return

    ranked = sdf.nlargest(20, 'net_return_pct')

    fig, axes = plt.subplots(1, 2, figsize=(16, 8))

    # Top combos by return
    ax = axes[0]
    labels = ranked['label']
    colors = ['green' if v > 0 else 'red' for v in ranked['net_return_pct']]
    ax.barh(range(len(ranked)), ranked['net_return_pct'], color=colors, alpha=0.7)
    ax.set_yticks(range(len(ranked)))
    ax.set_yticklabels(labels, fontsize=7)
    ax.set_xlabel('Net Return %')
    ax.set_title('Top 20 Param Combos by Return')
    ax.axvline(x=0, color='black', linewidth=0.5)
    ax.grid(True, alpha=0.3)

    # Sharpe
    ax = axes[1]
    sharpe_colors = ['green' if v > 0 else 'red' for v in ranked['sharpe']]
    ax.barh(range(len(ranked)), ranked['sharpe'], color=sharpe_colors, alpha=0.7)
    ax.set_yticks(range(len(ranked)))
    ax.set_yticklabels(labels, fontsize=7)
    ax.set_xlabel('Sharpe Ratio')
    ax.set_title('Top 20 Param Combos by Sharpe')
    ax.axvline(x=0, color='black', linewidth=0.5)
    ax.grid(True, alpha=0.3)

    plt.suptitle('Parameter Sweep — Funding Momentum', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f'{output_dir}/param_sweep.png', dpi=150)
    plt.close()
    print(f'Param sweep chart saved to {output_dir}/param_sweep.png')


def run_parameter_sweep(data_by_coin, tradeable_coins):
    print('\n' + '=' * 60)
    print('PARAMETER SWEEP')
    print('=' * 60)

    sweep_results = []
    total_combos = (len(config.SWEEP_SMOOTH_WINDOWS) * len(config.SWEEP_TREND_WINDOWS) *
                    len(config.SWEEP_MIN_FUNDING) * len(config.SWEEP_STOP_LOSS))
    print(f'Running {total_combos} parameter combinations...\n')

    count = 0
    for smooth in config.SWEEP_SMOOTH_WINDOWS:
        for trend in config.SWEEP_TREND_WINDOWS:
            for min_f in config.SWEEP_MIN_FUNDING:
                for sl in config.SWEEP_STOP_LOSS:
                    count += 1
                    label = f'sm={smooth} tr={trend} mf={min_f} sl={sl}%'

                    signals = generate_all_signals(
                        data_by_coin, tradeable_coins,
                        smooth_window=smooth,
                        trend_window=trend,
                        min_funding_bps=min_f,
                    )

                    sim = MomentumSimulator(
                        data_by_coin, signals, tradeable_coins,
                        stop_loss_pct=sl,
                    )
                    trades, eq_df = sim.run()

                    if trades:
                        stats = compute_stats(trades, eq_df, config.INITIAL_CAPITAL)
                        sweep_results.append({
                            'smooth': smooth, 'trend': trend,
                            'min_funding': min_f, 'stop_loss': sl,
                            'label': label,
                            **stats,
                        })
                        if count % 20 == 0 or stats['net_return_pct'] > 10:
                            print(f'  [{count}/{total_combos}] {label} → '
                                  f'ret={stats["net_return_pct"]:.1f}%, '
                                  f'sharpe={stats["sharpe"]:.2f}, '
                                  f'trades={stats["total_trades"]}, '
                                  f'DD={stats["max_drawdown_pct"]:.1f}%')
                    else:
                        sweep_results.append({
                            'smooth': smooth, 'trend': trend,
                            'min_funding': min_f, 'stop_loss': sl,
                            'label': label,
                            'total_trades': 0, 'net_return_pct': 0,
                            'sharpe': 0, 'max_drawdown_pct': 0,
                        })

    # Top 10
    ranked = sorted(sweep_results, key=lambda x: x.get('net_return_pct', -999), reverse=True)
    print('\n--- Top 10 Parameter Combos ---')
    for i, r in enumerate(ranked[:10]):
        print(f'  #{i+1} {r["label"]} → ret={r.get("net_return_pct",0):.1f}%, '
              f'sharpe={r.get("sharpe",0):.2f}, trades={r.get("total_trades",0)}, '
              f'DD={r.get("max_drawdown_pct",0):.1f}%')

    return sweep_results


def viability_verdict(stats, sweep_results):
    print('\n' + '=' * 60)
    print('VIABILITY VERDICT')
    print('=' * 60)

    checks = []

    # 1. Positive return
    ret_ok = stats.get('net_return_pct', 0) > 0
    checks.append((f'Positive return ({stats.get("net_return_pct", 0):.1f}%)', ret_ok))

    # 2. Price PnL is main driver (not just funding harvesting)
    price_pnl = abs(stats.get('price_pnl', 0))
    funding_pnl = abs(stats.get('funding_pnl', 0))
    price_driven = price_pnl > funding_pnl
    checks.append(('Price PnL is primary driver', price_driven))

    # 3. Sharpe > 0.5
    sharpe_ok = stats.get('sharpe', 0) > 0.5
    checks.append((f'Sharpe > 0.5 ({stats.get("sharpe", 0):.2f})', sharpe_ok))

    # 4. Max DD < 30%
    dd_ok = abs(stats.get('max_drawdown_pct', 0)) < 30
    checks.append((f'Max DD < 30% ({stats.get("max_drawdown_pct", 0):.1f}%)', dd_ok))

    # 5. Win rate > 35%
    wr_ok = stats.get('win_rate_pct', 0) > 35
    checks.append((f'Win rate > 35% ({stats.get("win_rate_pct", 0):.1f}%)', wr_ok))

    # 6. Multiple param sets profitable
    profitable = sum(1 for r in sweep_results if r.get('net_return_pct', 0) > 0)
    multi_ok = profitable >= len(sweep_results) * 0.3
    checks.append((f'>=30% params profitable ({profitable}/{len(sweep_results)})', multi_ok))

    # 7. Enough trades
    enough = stats.get('total_trades', 0) >= 20
    checks.append((f'Sufficient trades ({stats.get("total_trades", 0)})', enough))

    pass_count = sum(1 for _, v in checks if v)
    total = len(checks)

    for label, passed in checks:
        icon = 'PASS' if passed else 'FAIL'
        print(f'  [{icon}] {label}')

    print()
    if pass_count >= 6:
        print(f'VERDICT: VIABLE ({pass_count}/{total})')
    elif pass_count >= 4:
        print(f'VERDICT: MARGINAL ({pass_count}/{total})')
    else:
        print(f'VERDICT: NOT VIABLE ({pass_count}/{total})')

    return pass_count, total
