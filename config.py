# ============================================================
# Funding Rate Momentum Strategy — Config
# ============================================================

# Universe
COINS = [
    'BTC', 'ETH', 'SOL', 'DOGE', 'ARB', 'SUI', 'AVAX', 'LINK', 'WIF', '1000PEPE',
    'ONDO', 'XRP', 'ADA', 'HYPE', 'TIA', 'INJ', 'SEI', 'JUP', 'W', 'PENDLE',
]

# Signal: aggregate funding across these exchanges
SIGNAL_EXCHANGES = ['binance-futures', 'bybit', 'okex-swap', 'hyperliquid']

# Execution: trade on Hyperliquid
EXECUTION_EXCHANGE = 'hyperliquid'

# Data
LOOKBACK_DAYS = 365
RESOLUTION = '1h'

# Funding normalization: hours per settlement period
FUNDING_PERIODS = {
    'binance-futures': 8,
    'bybit': 8,
    'okex-swap': 8,
    'hyperliquid': 1,
    'deribit': 8,
    'bitget': 8,
}

# --- Signal Parameters ---
FUNDING_SMOOTH_WINDOW = 24      # hours to smooth funding rate (rolling mean)
FUNDING_TREND_WINDOW = 48       # hours to measure funding trend (slope)
MIN_FUNDING_BPS = 0.5           # minimum |smoothed funding| to enter (hourly bps)

# --- Risk / Sizing ---
INITIAL_CAPITAL = 1_000
LEVERAGE = 5                    # effective leverage multiplier
MAX_POSITION_PCT = 0.20         # 20% of equity allocated per position (before leverage)
MAX_POSITIONS = 5               # max simultaneous open positions
MAX_HOLDING_HOURS = 168         # force close after 7 days
STOP_LOSS_PCT = 5.0             # price-based stop-loss (% adverse price move)
TRAILING_STOP_PCT = 0.0         # 0 = disabled; > 0 = trailing stop from peak price (%)

# --- Execution Costs ---
SLIPPAGE_BPS = 5                # per fill
TAKER_FEE_BPS = 3.5             # Hyperliquid taker fee

# --- Parameter Sweep ---
SWEEP_SMOOTH_WINDOWS = [4, 8, 12, 24]
SWEEP_TREND_WINDOWS = [12, 24, 48]
SWEEP_MIN_FUNDING = [0.5, 1, 1.5, 2]
SWEEP_STOP_LOSS = [3, 5, 8]
