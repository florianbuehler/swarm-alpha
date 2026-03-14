"""
Risk manager — enforces all hard limits before any trade executes.
"""

import time
import logging
from typing import Dict, Optional

from core import Config, Action, Position

log = logging.getLogger("swarm.risk")


class RiskManager:

    def __init__(self, config: Config):
        self.config = config
        self.capital = config.capital
        self.start_capital = config.capital
        self.peak_capital = config.capital
        self.max_drawdown_seen = 0.0
        self.positions: Dict[str, Position] = {}
        self.trades_today = 0
        self.day_start = self._current_day()
        self.paused = False
        self.pause_reason = ""
        self.total_fees = 0.0
        self.realized_pnl = 0.0
        self.trade_count = 0
        self.win_count = 0
        # Trailing stop: tracks highest price since entry per symbol
        self.trailing_peak: Dict[str, float] = {}
        self.trailing_active: Dict[str, bool] = {}

    def can_open(self, symbol: str, order_value: float) -> tuple:
        """
        Check if a new entry is allowed.
        Returns (allowed: bool, reason: str)
        """
        if self.paused:
            return False, f"PAUSED: {self.pause_reason}"

        # Reset daily counter
        today = self._current_day()
        if today != self.day_start:
            self.trades_today = 0
            self.day_start = today

        # Daily trade limit
        if self.trades_today >= self.config.max_trades_per_day:
            return False, f"Daily trade limit ({self.config.max_trades_per_day})"

        # Exposure check
        current_exposure = self._total_exposure_usd()
        total_value = self.capital + current_exposure
        if total_value <= 0:
            return False, "No capital"

        new_exposure_pct = (current_exposure + order_value) / total_value
        if new_exposure_pct > self.config.max_exposure:
            return False, (f"Max exposure {self.config.max_exposure*100:.0f}% "
                          f"(current {current_exposure/total_value*100:.1f}%)")

        # Minimum trade size (Binance)
        if order_value < 10:
            return False, "Below minimum trade size ($10)"

        return True, "OK"

    def can_close(self, symbol: str) -> tuple:
        """Check if we have a position to close."""
        if symbol not in self.positions or self.positions[symbol].qty <= 0:
            return False, "No position"
        return True, "OK"

    def check_exits(self, prices: Dict[str, float]) -> list:
        """
        Check all positions against exit conditions.
        Returns list of (symbol, reason) tuples for positions to close.

        Exit conditions (checked in priority order):
        1. Stop-loss: price < entry * (1 - stop_loss)
        2. Take-profit: price > entry * (1 + take_profit)
        3. Trailing stop: once position reaches +activate%, trail at distance% below peak
        """
        to_close = []
        for symbol, pos in self.positions.items():
            if pos.qty <= 0:
                continue
            price = prices.get(symbol)
            if price is None:
                continue

            pnl_pct = pos.pnl_pct(price) / 100  # as fraction

            # ── 1. Hard stop-loss ──
            if pnl_pct < -self.config.stop_loss:
                to_close.append((symbol, "STOP_LOSS"))
                log.warning(f"STOP-LOSS {symbol} at {pnl_pct*100:+.2f}% "
                           f"(limit: -{self.config.stop_loss*100:.1f}%)")
                continue

            # ── 2. Take-profit ──
            if pnl_pct >= self.config.take_profit:
                to_close.append((symbol, "TAKE_PROFIT"))
                log.info(f"TAKE-PROFIT {symbol} at {pnl_pct*100:+.2f}% "
                        f"(target: +{self.config.take_profit*100:.1f}%)")
                continue

            # ── 3. Trailing stop ──
            # Update peak price tracking
            if symbol not in self.trailing_peak:
                self.trailing_peak[symbol] = pos.weighted_entry
                self.trailing_active[symbol] = False

            if price > self.trailing_peak[symbol]:
                self.trailing_peak[symbol] = price

            # Activate trailing stop once profit threshold is reached
            if not self.trailing_active.get(symbol, False):
                if pnl_pct >= self.config.trailing_stop_activate:
                    self.trailing_active[symbol] = True
                    log.info(f"TRAILING-STOP activated for {symbol} "
                            f"at {pnl_pct*100:+.2f}% (peak: ${price:,.2f})")

            # Check if trailing stop is hit
            if self.trailing_active.get(symbol, False):
                peak = self.trailing_peak[symbol]
                trail_price = peak * (1 - self.config.trailing_stop_distance)
                if price <= trail_price:
                    drop_from_peak = (peak - price) / peak * 100
                    to_close.append((symbol, "TRAILING_STOP"))
                    log.info(f"TRAILING-STOP {symbol} hit: "
                            f"peak=${peak:,.2f} trail=${trail_price:,.2f} "
                            f"now=${price:,.2f} (-{drop_from_peak:.2f}% from peak)")
                    continue

        return to_close

    def check_drawdown(self):
        """Check max drawdown and pause if breached."""
        total_value = self.portfolio_value({})
        if total_value > self.peak_capital:
            self.peak_capital = total_value
        if self.peak_capital > 0:
            dd = (self.peak_capital - total_value) / self.peak_capital
            self.max_drawdown_seen = max(self.max_drawdown_seen, dd)
            if dd >= self.config.max_drawdown and not self.paused:
                self.paused = True
                self.pause_reason = (f"Max drawdown {dd*100:.1f}% >= "
                                    f"{self.config.max_drawdown*100:.0f}%")
                log.error(f"BOT PAUSED: {self.pause_reason}")

    def open_position(self, symbol: str, qty: float, price: float,
                      fee: float, strategy: str):
        """Record a new entry."""
        timestamp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        if symbol in self.positions and self.positions[symbol].qty > 0:
            # Pyramiding — add to existing position
            self.positions[symbol].add_entry(price, qty, timestamp, strategy)
        else:
            pos = Position(symbol=symbol, qty=qty, weighted_entry=price)
            pos.add_entry(price, qty, timestamp, strategy)
            self.positions[symbol] = pos

        self.capital -= qty * price + fee
        self.total_fees += fee
        self.trades_today += 1
        self.trade_count += 1

    def close_position(self, symbol: str, net_value: float, fee: float,
                       exit_price: float) -> dict:
        """Close entire position and record P&L."""
        pos = self.positions.get(symbol)
        if pos is None or pos.qty <= 0:
            return {}

        pnl = net_value - (pos.qty * pos.weighted_entry)
        pnl_pct = (exit_price / pos.weighted_entry - 1) * 100 if pos.weighted_entry > 0 else 0

        result = {
            "symbol": symbol,
            "entry": pos.weighted_entry,
            "exit": exit_price,
            "qty": pos.qty,
            "pnl_usd": round(pnl, 2),
            "pnl_pct": round(pnl_pct, 3),
            "fee": round(fee, 2),
            "entries": len(pos.entries),
        }

        self.capital += net_value
        self.total_fees += fee
        self.realized_pnl += pnl
        self.trades_today += 1
        self.trade_count += 1
        if pnl > 0:
            self.win_count += 1

        # Clear position and trailing state
        self.positions[symbol] = Position(symbol=symbol, qty=0, weighted_entry=0)
        self.trailing_peak.pop(symbol, None)
        self.trailing_active.pop(symbol, None)

        return result

    def entry_size_usd(self) -> float:
        """Calculate dollar value for next entry."""
        total_value = self.capital + self._total_exposure_usd()
        return total_value * self.config.entry_size

    def portfolio_value(self, prices: Dict[str, float]) -> float:
        """Total portfolio value (cash + positions at market)."""
        pos_value = 0.0
        for symbol, pos in self.positions.items():
            if pos.qty > 0:
                price = prices.get(symbol)
                if price:
                    pos_value += pos.current_value(price)
                else:
                    pos_value += pos.qty * pos.weighted_entry
        return self.capital + pos_value

    def exposure_pct(self, prices: Dict[str, float] = None) -> float:
        """Current exposure as percentage of portfolio."""
        prices = prices or {}
        total = self.portfolio_value(prices)
        if total <= 0:
            return 0
        return self._total_exposure_usd(prices) / total

    def win_rate(self) -> float:
        if self.trade_count == 0:
            return 0
        # Only count round-trips (trade_count includes opens+closes)
        round_trips = self.trade_count // 2
        return (self.win_count / round_trips * 100) if round_trips > 0 else 0

    def get_status(self, prices: Dict[str, float] = None) -> dict:
        prices = prices or {}
        pv = self.portfolio_value(prices)
        return {
            "capital": round(self.capital, 2),
            "portfolio_value": round(pv, 2),
            "exposure_pct": round(self.exposure_pct(prices) * 100, 1),
            "realized_pnl": round(self.realized_pnl, 2),
            "total_return_pct": round((pv - self.start_capital) / self.start_capital * 100, 2),
            "total_fees": round(self.total_fees, 2),
            "trades": self.trade_count,
            "win_rate": round(self.win_rate(), 1),
            "max_drawdown_pct": round(self.max_drawdown_seen * 100, 2),
            "paused": self.paused,
            "positions": {
                s: {"qty": p.qty, "entry": p.weighted_entry, "entries": len(p.entries)}
                for s, p in self.positions.items() if p.qty > 0
            },
        }

    def _total_exposure_usd(self, prices: Dict[str, float] = None) -> float:
        prices = prices or {}
        total = 0.0
        for symbol, pos in self.positions.items():
            if pos.qty > 0:
                price = prices.get(symbol, pos.weighted_entry)
                total += pos.qty * price
        return total

    @staticmethod
    def _current_day() -> str:
        return time.strftime("%Y-%m-%d", time.gmtime())

    def unpause(self):
        """Manual unpause after drawdown review."""
        self.paused = False
        self.pause_reason = ""
        self.peak_capital = self.portfolio_value({})
        log.info("Bot UNPAUSED — peak capital reset")
