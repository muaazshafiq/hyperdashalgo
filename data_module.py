import os
import pandas as pd
import numpy as np
from dotenv import load_dotenv
from velodata import lib as velo

import config


def init_client():
    load_dotenv()
    api_key = os.getenv('VELO_API_KEY')
    if not api_key:
        raise RuntimeError('VELO_API_KEY not found in .env')
    return velo.client(api_key)


def fetch_data(client):
    """Fetch funding_rate + close_price for all coins across signal exchanges."""
    now = client.timestamp()
    begin = now - (1000 * 60 * 60 * 24 * config.LOOKBACK_DAYS)

    params = {
        'type': 'futures',
        'columns': ['close_price', 'funding_rate'],
        'exchanges': config.SIGNAL_EXCHANGES,
        'coins': config.COINS,
        'begin': begin,
        'end': now,
        'resolution': config.RESOLUTION,
    }

    print(f'Fetching {config.LOOKBACK_DAYS} days of data for {len(config.COINS)} coins '
          f'across {len(config.SIGNAL_EXCHANGES)} exchanges...')

    rows = []
    for batch in client.stream_rows(client.batch_rows(params)):
        rows.append(batch)

    if not rows:
        raise RuntimeError('No data returned from Velo API')

    df = pd.concat(rows, ignore_index=True)
    print(f'Fetched {len(df)} rows')
    return df


def normalize_and_reshape(df):
    """Reshape into {coin: DataFrame with MultiIndex columns (exchange, field)}.

    Normalizes funding rates to per-hour.
    """
    if 'time' in df.columns and 'timestamp' not in df.columns:
        df = df.rename(columns={'time': 'timestamp'})

    required = {'coin', 'exchange', 'timestamp', 'close_price', 'funding_rate'}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f'Missing columns: {missing}')

    df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')

    data_by_coin = {}
    for coin in df['coin'].unique():
        coin_df = df[df['coin'] == coin].copy()
        exchanges_present = coin_df['exchange'].unique()

        pieces = {}
        for exch in exchanges_present:
            edf = coin_df[coin_df['exchange'] == exch][
                ['timestamp', 'close_price', 'funding_rate']
            ].set_index('timestamp').sort_index()
            edf = edf[~edf.index.duplicated(keep='last')]

            period = config.FUNDING_PERIODS.get(exch, 8)
            edf['funding_rate_hourly'] = edf['funding_rate'] / period

            for col in edf.columns:
                pieces[(exch, col)] = edf[col]

        if not pieces:
            continue

        combined = pd.DataFrame(pieces)
        combined.columns = pd.MultiIndex.from_tuples(combined.columns,
                                                     names=['exchange', 'field'])
        data_by_coin[coin] = combined

    return data_by_coin


def log_data_quality(data_by_coin):
    """Print coverage summary."""
    print('\n--- Data Quality Summary ---')
    print(f'{"Coin":<12}', end='')
    for exch in config.SIGNAL_EXCHANGES:
        label = exch.split('-')[0][:6]
        print(f'{label:>10}', end='')
    print(f'{"Total hrs":>12}')
    print('-' * (12 + 10 * len(config.SIGNAL_EXCHANGES) + 12))

    for coin in sorted(data_by_coin.keys()):
        cdf = data_by_coin[coin]
        total_hours = len(cdf)
        print(f'{coin:<12}', end='')
        for exch in config.SIGNAL_EXCHANGES:
            if exch in cdf.columns.get_level_values('exchange'):
                non_null = cdf[(exch, 'funding_rate_hourly')].notna().sum()
                pct = non_null / total_hours * 100 if total_hours > 0 else 0
                print(f'{pct:>9.1f}%', end='')
            else:
                print(f'{"N/A":>10}', end='')
        print(f'{total_hours:>12}')


def get_tradeable_coins(data_by_coin):
    """Return list of coins that have execution exchange data with >= 80% coverage."""
    tradeable = []
    exec_exch = config.EXECUTION_EXCHANGE
    for coin, cdf in data_by_coin.items():
        if exec_exch not in cdf.columns.get_level_values('exchange'):
            continue
        total = len(cdf)
        non_null = cdf[(exec_exch, 'close_price')].notna().sum()
        if non_null / total * 100 >= 80:
            tradeable.append(coin)
    return sorted(tradeable)


def load_all_data():
    """Main entry: fetch, normalize, validate. Returns (data_by_coin, tradeable_coins, client)."""
    client = init_client()
    raw = fetch_data(client)
    data_by_coin = normalize_and_reshape(raw)
    log_data_quality(data_by_coin)
    tradeable = get_tradeable_coins(data_by_coin)

    print(f'\nTradeable coins on {config.EXECUTION_EXCHANGE}: {len(tradeable)}')
    print(f'  {", ".join(tradeable)}')

    return data_by_coin, tradeable, client
