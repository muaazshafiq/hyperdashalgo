import pandas as pd
import numpy as np

import config

# Price trend MA window (hours) for confirmation
PRICE_TREND_WINDOW = 48


def compute_aggregate_funding(coin_df):
    """Compute mean hourly funding rate across all available exchanges for a coin."""
    funding_cols = []
    for exch in config.SIGNAL_EXCHANGES:
        col = (exch, 'funding_rate_hourly')
        if col in coin_df.columns:
            funding_cols.append(coin_df[col])

    if not funding_cols:
        return pd.Series(dtype=float)

    stacked = pd.concat(funding_cols, axis=1)
    return stacked.mean(axis=1)


def get_exec_price(coin_df):
    """Get execution exchange close price series."""
    col = (config.EXECUTION_EXCHANGE, 'close_price')
    if col in coin_df.columns:
        return coin_df[col]
    return pd.Series(dtype=float)


def compute_funding_slope(series, window):
    """Compute rolling linear slope of a series over a given window."""
    def _slope(arr):
        arr = arr[~np.isnan(arr)]
        if len(arr) < 3:
            return np.nan
        x = np.arange(len(arr))
        return np.polyfit(x, arr, 1)[0]

    return series.rolling(window, min_periods=max(3, window // 2)).apply(_slope, raw=True)


def generate_signals(coin_df, smooth_window=None, trend_window=None,
                     min_funding_bps=None):
    """Generate momentum entry/exit signals for one coin.

    Entry requires BOTH:
      1. Funding rate elevated and trending in direction
      2. Price trend confirms direction (price above/below MA)
    """
    smooth_window = smooth_window if smooth_window is not None else config.FUNDING_SMOOTH_WINDOW
    trend_window = trend_window if trend_window is not None else config.FUNDING_TREND_WINDOW
    min_funding_bps = min_funding_bps if min_funding_bps is not None else config.MIN_FUNDING_BPS

    agg = compute_aggregate_funding(coin_df)
    price = get_exec_price(coin_df)
    if agg.empty or price.empty:
        return None

    signals = pd.DataFrame(index=coin_df.index)
    signals['agg_funding'] = agg
    signals['smoothed_funding'] = agg.rolling(smooth_window, min_periods=max(1, smooth_window // 2)).mean()
    signals['funding_bps'] = signals['smoothed_funding'] * 10_000
    signals['funding_slope'] = compute_funding_slope(signals['smoothed_funding'], trend_window)

    # Price trend: price vs its moving average
    signals['price'] = price
    signals['price_ma'] = price.rolling(PRICE_TREND_WINDOW, min_periods=PRICE_TREND_WINDOW // 2).mean()
    signals['price_above_ma'] = price > signals['price_ma']
    signals['price_below_ma'] = price < signals['price_ma']

    # Price momentum: rate of change over trend window
    signals['price_roc'] = price.pct_change(trend_window) * 100

    # Entry conditions: funding signal + price trend confirmation
    # LONG: funding positive & rising & price above MA & positive ROC
    long_signal = (
        (signals['funding_bps'] > min_funding_bps) &
        (signals['funding_slope'] > 0) &
        (signals['price_above_ma']) &
        (signals['price_roc'] > 0)
    )
    # SHORT: funding negative & falling & price below MA & negative ROC
    short_signal = (
        (signals['funding_bps'] < -min_funding_bps) &
        (signals['funding_slope'] < 0) &
        (signals['price_below_ma']) &
        (signals['price_roc'] < 0)
    )

    signals['signal'] = 0
    signals.loc[long_signal, 'signal'] = 1
    signals.loc[short_signal, 'signal'] = -1

    # Exit: funding slope flips sign OR funding crosses zero OR price crosses MA against position
    prev_slope = signals['funding_slope'].shift(1)
    slope_flip = (signals['funding_slope'] * prev_slope) < 0
    funding_cross_zero = (signals['smoothed_funding'] * signals['smoothed_funding'].shift(1)) < 0

    signals['exit_signal'] = slope_flip | funding_cross_zero

    signals = signals.dropna(subset=['funding_slope', 'price_ma'])
    return signals


def generate_all_signals(data_by_coin, tradeable_coins, smooth_window=None,
                          trend_window=None, min_funding_bps=None):
    """Generate signals for all tradeable coins."""
    all_signals = {}
    for coin in tradeable_coins:
        if coin not in data_by_coin:
            continue
        sigs = generate_signals(
            data_by_coin[coin],
            smooth_window=smooth_window,
            trend_window=trend_window,
            min_funding_bps=min_funding_bps,
        )
        if sigs is not None and len(sigs) > 0:
            all_signals[coin] = sigs

    return all_signals


def summarize_signals(all_signals):
    """Print signal summary."""
    print('\n--- Signal Summary ---')
    print(f'{"Coin":<12} {"Long Hrs":>10} {"Short Hrs":>10} {"Flat Hrs":>10} '
          f'{"Avg|Fund|bp":>12} {"Max|Fund|bp":>12}')
    print('-' * 68)

    total_long = 0
    total_short = 0
    for coin in sorted(all_signals.keys()):
        sdf = all_signals[coin]
        longs = (sdf['signal'] == 1).sum()
        shorts = (sdf['signal'] == -1).sum()
        flats = (sdf['signal'] == 0).sum()
        total_long += longs
        total_short += shorts
        avg_f = sdf['funding_bps'].abs().mean()
        max_f = sdf['funding_bps'].abs().max()
        if longs > 0 or shorts > 0:
            print(f'{coin:<12} {longs:>10} {shorts:>10} {flats:>10} '
                  f'{avg_f:>11.2f} {max_f:>11.2f}')

    print(f'\nTotal signal hours: {total_long} long, {total_short} short')
    return total_long + total_short
