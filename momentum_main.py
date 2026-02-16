#!/usr/bin/env python3
"""Funding Rate Momentum Strategy — Backtester."""

import os
import sys
import json

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pandas as pd

import config
from data_module import load_all_data
from momentum_signal import generate_all_signals, summarize_signals
from momentum_sim import MomentumSimulator
from momentum_backtest import (compute_stats, print_stats, generate_plots,
                                run_parameter_sweep, generate_sweep_plot,
                                viability_verdict)


def main():
    output_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'output')
    os.makedirs(output_dir, exist_ok=True)

    # --- STEP 1: Load data ---
    print('=' * 60)
    print('STEP 1: DATA LOADING')
    print('=' * 60)
    data_by_coin, tradeable_coins, client = load_all_data()

    if not tradeable_coins:
        print('ERROR: No tradeable coins found.')
        sys.exit(1)

    # --- STEP 2: Generate signals (default params) ---
    print('\n' + '=' * 60)
    print('STEP 2: SIGNAL GENERATION (default params)')
    print('=' * 60)
    all_signals = generate_all_signals(data_by_coin, tradeable_coins)
    total_signals = summarize_signals(all_signals)

    if total_signals == 0:
        print('WARNING: No entry signals generated.')

    # --- STEP 3: Parameter sweep ---
    sweep_results = run_parameter_sweep(data_by_coin, tradeable_coins)

    # --- STEP 4: Full backtest with default params ---
    print('\n' + '=' * 60)
    print('STEP 4: FULL BACKTEST (default params)')
    print('=' * 60)
    print(f'Capital: ${config.INITIAL_CAPITAL}, Leverage: {config.LEVERAGE}x, '
          f'Stop-loss: {config.STOP_LOSS_PCT}%')

    sim = MomentumSimulator(data_by_coin, all_signals, tradeable_coins)
    trades, equity_df = sim.run()

    if not trades:
        print('No trades executed.')
        if sweep_results:
            generate_sweep_plot(sweep_results, output_dir)
        sys.exit(0)

    # --- STEP 5: Stats ---
    stats = compute_stats(trades, equity_df, config.INITIAL_CAPITAL)
    print_stats(stats)

    # --- STEP 6: Outputs ---
    print('\n' + '=' * 60)
    print('STEP 6: GENERATING OUTPUTS')
    print('=' * 60)

    trade_log = pd.DataFrame([t.to_dict() for t in trades])
    trade_log.to_csv(os.path.join(output_dir, 'trade_log.csv'), index=False)
    print(f'Trade log: {output_dir}/trade_log.csv')

    with open(os.path.join(output_dir, 'stats.json'), 'w') as f:
        json.dump(stats, f, indent=2, default=str)
    print(f'Stats: {output_dir}/stats.json')

    generate_plots(trades, equity_df, stats, output_dir)
    if sweep_results:
        generate_sweep_plot(sweep_results, output_dir)

    # --- STEP 7: Verdict ---
    viability_verdict(stats, sweep_results)


if __name__ == '__main__':
    main()
