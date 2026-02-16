from dataclasses import dataclass, field
from typing import List, Optional
import pandas as pd
import numpy as np

import config


@dataclass
class Trade:
    coin: str
    direction: int              # +1 long, -1 short
    entry_time: pd.Timestamp
    entry_price: float
    notional: float             # leveraged notional
    base_alloc: float           # equity allocated (before leverage)
    exit_time: Optional[pd.Timestamp] = None
    exit_price: float = 0.0
    price_pnl: float = 0.0
    funding_pnl: float = 0.0
    total_fees: float = 0.0
    net_pnl: float = 0.0
    hours_held: int = 0
    peak_pnl: float = 0.0      # for trailing stop
    exit_reason: str = ''

    def to_dict(self):
        return {
            'coin': self.coin,
            'direction': 'LONG' if self.direction == 1 else 'SHORT',
            'entry_time': self.entry_time,
            'exit_time': self.exit_time,
            'entry_price': self.entry_price,
            'exit_price': self.exit_price,
            'notional': self.notional,
            'price_pnl': self.price_pnl,
            'funding_pnl': self.funding_pnl,
            'total_fees': self.total_fees,
            'net_pnl': self.net_pnl,
            'hours_held': self.hours_held,
            'exit_reason': self.exit_reason,
        }


class MomentumSimulator:
    def __init__(self, data_by_coin, all_signals, tradeable_coins,
                 capital=None, leverage=None, stop_loss_pct=None,
                 trailing_stop_pct=None):
        self.data_by_coin = data_by_coin
        self.all_signals = all_signals
        self.tradeable_coins = tradeable_coins
        self.initial_capital = capital if capital is not None else config.INITIAL_CAPITAL
        self.leverage = leverage if leverage is not None else config.LEVERAGE
        self.stop_loss_pct = stop_loss_pct if stop_loss_pct is not None else config.STOP_LOSS_PCT
        self.trailing_stop_pct = (trailing_stop_pct if trailing_stop_pct is not None
                                  else config.TRAILING_STOP_PCT)
        self.equity = self.initial_capital
        self.open_positions: List[Trade] = []
        self.closed_trades: List[Trade] = []
        self.equity_curve = []
        self.exec_exch = config.EXECUTION_EXCHANGE

    def _get_timestamps(self):
        """Union of all timestamps from signal DataFrames."""
        all_ts = set()
        for sdf in self.all_signals.values():
            all_ts.update(sdf.index)
        return sorted(all_ts)

    def _get_price(self, coin, ts):
        """Get execution exchange close price."""
        cdf = self.data_by_coin.get(coin)
        if cdf is None or ts not in cdf.index:
            return None
        try:
            val = cdf.loc[ts, (self.exec_exch, 'close_price')]
            return val if pd.notna(val) else None
        except KeyError:
            return None

    def _get_exec_funding(self, coin, ts):
        """Get execution exchange hourly funding rate."""
        cdf = self.data_by_coin.get(coin)
        if cdf is None or ts not in cdf.index:
            return 0.0
        try:
            val = cdf.loc[ts, (self.exec_exch, 'funding_rate_hourly')]
            return val if pd.notna(val) else 0.0
        except KeyError:
            return 0.0

    def _entry_fee(self, notional):
        return notional * (config.SLIPPAGE_BPS + config.TAKER_FEE_BPS) / 10_000

    def _exit_fee(self, notional):
        return notional * (config.SLIPPAGE_BPS + config.TAKER_FEE_BPS) / 10_000

    def _has_position(self, coin):
        return any(t.coin == coin for t in self.open_positions)

    def _update_trade(self, trade, ts):
        """Apply one hour of funding + mark-to-market. Returns exit_reason or None."""
        trade.hours_held += 1

        # Funding PnL: longs pay when rate > 0, shorts receive
        rate = self._get_exec_funding(trade.coin, ts)
        funding = -trade.direction * rate * trade.notional
        trade.funding_pnl += funding

        # Mark-to-market price PnL
        current_price = self._get_price(trade.coin, ts)
        if current_price is None or current_price == 0:
            return None

        price_return = (current_price - trade.entry_price) / trade.entry_price
        trade.price_pnl = trade.direction * price_return * trade.notional

        # Price-based stop-loss: % adverse price move from entry
        adverse_price_move = -trade.direction * (current_price - trade.entry_price) / trade.entry_price * 100
        if adverse_price_move >= self.stop_loss_pct:
            return 'stop_loss'

        # Track peak favorable price move for trailing stop
        favorable_price_move = trade.direction * (current_price - trade.entry_price) / trade.entry_price * 100
        if favorable_price_move > trade.peak_pnl:
            trade.peak_pnl = favorable_price_move  # reusing peak_pnl to store peak price %

        # Trailing stop: from peak favorable price move
        if self.trailing_stop_pct > 0 and trade.peak_pnl > 0:
            drawback = trade.peak_pnl - favorable_price_move
            if drawback >= self.trailing_stop_pct:
                return 'trailing_stop'

        # Max holding time
        if trade.hours_held >= config.MAX_HOLDING_HOURS:
            return 'time_stop'

        return None

    def _close_trade(self, trade, ts, reason):
        """Finalize and close a trade."""
        trade.exit_time = ts
        trade.exit_price = self._get_price(trade.coin, ts) or trade.entry_price
        trade.exit_reason = reason

        # Final price PnL
        price_return = (trade.exit_price - trade.entry_price) / trade.entry_price
        trade.price_pnl = trade.direction * price_return * trade.notional

        # Exit fee
        trade.total_fees += self._exit_fee(trade.notional)

        trade.net_pnl = trade.price_pnl + trade.funding_pnl - trade.total_fees
        self.equity += trade.net_pnl
        self.closed_trades.append(trade)

    def run(self):
        """Run the full simulation."""
        timestamps = self._get_timestamps()
        if not timestamps:
            return [], pd.DataFrame()

        for ts in timestamps:
            # 1. Update open positions: funding + price + stop checks
            to_close = []
            for trade in self.open_positions:
                reason = self._update_trade(trade, ts)
                if reason:
                    to_close.append((trade, reason))

            # 2. Check signal-based exits
            for trade in self.open_positions:
                if trade in [t for t, _ in to_close]:
                    continue
                sdf = self.all_signals.get(trade.coin)
                if sdf is None or ts not in sdf.index:
                    continue
                row = sdf.loc[ts]
                # Exit if exit_signal fires
                if row['exit_signal']:
                    to_close.append((trade, 'funding_decay'))
                    continue
                # Exit if signal flips direction
                if row['signal'] != 0 and row['signal'] != trade.direction:
                    to_close.append((trade, 'signal_reversal'))

            # 3. Execute closes
            for trade, reason in to_close:
                if trade in self.open_positions:
                    self._close_trade(trade, ts, reason)
                    self.open_positions.remove(trade)

            # 4. Check entries
            if len(self.open_positions) < config.MAX_POSITIONS:
                candidates = []
                for coin in self.tradeable_coins:
                    if self._has_position(coin):
                        continue
                    sdf = self.all_signals.get(coin)
                    if sdf is None or ts not in sdf.index:
                        continue
                    row = sdf.loc[ts]
                    if row['signal'] == 0:
                        continue
                    candidates.append({
                        'coin': coin,
                        'direction': int(row['signal']),
                        'strength': abs(row['funding_bps']),
                    })

                # Prioritize by funding strength
                candidates.sort(key=lambda x: x['strength'], reverse=True)
                slots = config.MAX_POSITIONS - len(self.open_positions)

                for cand in candidates[:slots]:
                    price = self._get_price(cand['coin'], ts)
                    if price is None or price == 0:
                        continue

                    base_alloc = self.equity * config.MAX_POSITION_PCT
                    notional = base_alloc * self.leverage
                    entry_fee = self._entry_fee(notional)

                    trade = Trade(
                        coin=cand['coin'],
                        direction=cand['direction'],
                        entry_time=ts,
                        entry_price=price,
                        notional=notional,
                        base_alloc=base_alloc,
                        total_fees=entry_fee,
                    )
                    self.open_positions.append(trade)

            # 5. Compute mark-to-market equity for curve
            unrealized = 0.0
            for trade in self.open_positions:
                p = self._get_price(trade.coin, ts)
                if p and trade.entry_price:
                    pr = (p - trade.entry_price) / trade.entry_price
                    unrealized += trade.direction * pr * trade.notional
                unrealized += trade.funding_pnl - trade.total_fees

            self.equity_curve.append({
                'timestamp': ts,
                'equity': self.equity + unrealized,
                'realized_equity': self.equity,
                'open_positions': len(self.open_positions),
            })

        # Force-close remaining positions
        if self.open_positions:
            last_ts = timestamps[-1]
            for trade in list(self.open_positions):
                self._close_trade(trade, last_ts, 'end_of_backtest')
            self.open_positions.clear()

        return self.closed_trades, pd.DataFrame(self.equity_curve)
