"""
Market data store — holds OHLCV candles and computes technical indicators.
All indicator math is done here, strategies only consume the results.
"""

import math
from collections import deque
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from core import Candle


@dataclass
class Indicators:
    """Pre-computed indicators for a single symbol + timeframe."""
    ema_9: float = 0.0
    ema_21: float = 0.0
    ema_12: float = 0.0
    ema_26: float = 0.0
    rsi_14: float = 50.0
    adx_14: float = 0.0
    atr_14: float = 0.0
    bb_upper: float = 0.0
    bb_lower: float = 0.0
    bb_mid: float = 0.0
    bb_width: float = 0.0
    macd: float = 0.0
    macd_signal: float = 0.0
    macd_hist: float = 0.0
    donchian_high: float = 0.0
    donchian_low: float = 0.0
    price: float = 0.0
    prev_price: float = 0.0
    volume: float = 0.0


class MarketStore:
    """Stores candles and computes indicators for all symbols and timeframes."""

    def __init__(self, max_candles: int = 1000):
        self.max_candles = max_candles
        # candles[symbol][timeframe] = deque of Candle
        self.candles: Dict[str, Dict[str, deque]] = {}
        # Cached EMA state for incremental updates
        self._ema_state: Dict[str, Dict[str, Dict[int, float]]] = {}
        # RSI state
        self._rsi_state: Dict[str, Dict[str, Dict]] = {}
        # MACD signal EMA state
        self._macd_signal_state: Dict[str, Dict[str, float]] = {}

    def init_symbol(self, symbol: str, timeframes: List[str]):
        self.candles[symbol] = {}
        self._ema_state[symbol] = {}
        self._rsi_state[symbol] = {}
        self._macd_signal_state[symbol] = {}
        for tf in timeframes:
            self.candles[symbol][tf] = deque(maxlen=self.max_candles)
            self._ema_state[symbol][tf] = {}
            self._rsi_state[symbol][tf] = {}
            self._macd_signal_state[symbol][tf] = 0.0

    def add_candles(self, symbol: str, timeframe: str, candles: List[Candle]):
        """Add historical candles (bulk load). Recomputes EMA state from scratch."""
        if symbol not in self.candles:
            return
        dq = self.candles[symbol][timeframe]
        for c in candles:
            dq.append(c)
        # Rebuild EMA state after bulk load
        self._rebuild_ema_state(symbol, timeframe)
        self._rebuild_rsi_state(symbol, timeframe)
        self._rebuild_macd_signal_state(symbol, timeframe)

    def add_candle(self, symbol: str, timeframe: str, candle: Candle):
        """Add a single new candle (live update). Incremental EMA update."""
        if symbol not in self.candles:
            return
        dq = self.candles[symbol][timeframe]
        dq.append(candle)
        self._update_ema_incremental(symbol, timeframe, candle.close)
        self._update_rsi_incremental(symbol, timeframe, candle.close)
        self._update_macd_signal_incremental(symbol, timeframe)

    def get_indicators(self, symbol: str, timeframe: str) -> Optional[Indicators]:
        """Compute current indicators from stored candles."""
        if symbol not in self.candles or timeframe not in self.candles[symbol]:
            return None
        dq = self.candles[symbol][timeframe]
        if len(dq) < 30:
            return None

        closes = [c.close for c in dq]
        highs = [c.high for c in dq]
        lows = [c.low for c in dq]
        volumes = [c.volume for c in dq]

        ema_state = self._ema_state[symbol][timeframe]
        rsi_state = self._rsi_state[symbol][timeframe]

        # Bollinger Bands (20-period)
        bb_mid = _sma(closes, 20)
        bb_std = _std(closes, 20)
        bb_upper = bb_mid + 2 * bb_std
        bb_lower = bb_mid - 2 * bb_std
        bb_width = (bb_upper - bb_lower) / bb_mid if bb_mid > 0 else 0

        # ATR (14-period)
        atr = _atr(highs, lows, closes, 14)

        # ADX (14-period)
        adx = _adx(highs, lows, closes, 14)

        # Donchian Channel (20-period)
        dc_highs = highs[-20:] if len(highs) >= 20 else highs
        dc_lows = lows[-20:] if len(lows) >= 20 else lows

        # MACD
        macd_line = ema_state.get(12, closes[-1]) - ema_state.get(26, closes[-1])
        macd_signal = self._macd_signal_state[symbol][timeframe]
        macd_hist = macd_line - macd_signal

        return Indicators(
            ema_9=ema_state.get(9, closes[-1]),
            ema_21=ema_state.get(21, closes[-1]),
            ema_12=ema_state.get(12, closes[-1]),
            ema_26=ema_state.get(26, closes[-1]),
            rsi_14=rsi_state.get("value", 50.0),
            adx_14=adx,
            atr_14=atr,
            bb_upper=bb_upper,
            bb_lower=bb_lower,
            bb_mid=bb_mid,
            bb_width=bb_width,
            macd=macd_line,
            macd_signal=macd_signal,
            macd_hist=macd_hist,
            donchian_high=max(dc_highs),
            donchian_low=min(dc_lows),
            price=closes[-1],
            prev_price=closes[-2] if len(closes) > 1 else closes[-1],
            volume=volumes[-1] if volumes else 0,
        )

    def get_closes(self, symbol: str, timeframe: str, n: int = 0) -> List[float]:
        """Get last n close prices (0 = all)."""
        if symbol not in self.candles or timeframe not in self.candles[symbol]:
            return []
        dq = self.candles[symbol][timeframe]
        closes = [c.close for c in dq]
        return closes[-n:] if n > 0 else closes

    def candle_count(self, symbol: str, timeframe: str) -> int:
        if symbol not in self.candles or timeframe not in self.candles[symbol]:
            return 0
        return len(self.candles[symbol][timeframe])

    # ── EMA state management ──

    def _rebuild_ema_state(self, symbol: str, tf: str):
        closes = [c.close for c in self.candles[symbol][tf]]
        if not closes:
            return
        for period in [9, 12, 21, 26]:
            self._ema_state[symbol][tf][period] = _ema_full(closes, period)

    def _update_ema_incremental(self, symbol: str, tf: str, price: float):
        for period in [9, 12, 21, 26]:
            k = 2 / (period + 1)
            prev = self._ema_state[symbol][tf].get(period, price)
            self._ema_state[symbol][tf][period] = price * k + prev * (1 - k)

    # ── RSI state management ──

    def _rebuild_rsi_state(self, symbol: str, tf: str):
        closes = [c.close for c in self.candles[symbol][tf]]
        if len(closes) < 16:
            self._rsi_state[symbol][tf] = {"value": 50.0, "avg_gain": 0, "avg_loss": 0}
            return
        period = 14
        gains = []
        losses = []
        for i in range(1, len(closes)):
            d = closes[i] - closes[i - 1]
            gains.append(d if d > 0 else 0)
            losses.append(-d if d < 0 else 0)

        # Initial SMA
        avg_gain = sum(gains[:period]) / period
        avg_loss = sum(losses[:period]) / period

        # Wilder smoothing
        for i in range(period, len(gains)):
            avg_gain = (avg_gain * (period - 1) + gains[i]) / period
            avg_loss = (avg_loss * (period - 1) + losses[i]) / period

        if avg_loss == 0:
            rsi_val = 100.0
        else:
            rs = avg_gain / avg_loss
            rsi_val = 100 - 100 / (1 + rs)

        self._rsi_state[symbol][tf] = {
            "value": rsi_val, "avg_gain": avg_gain, "avg_loss": avg_loss
        }

    def _update_rsi_incremental(self, symbol: str, tf: str, price: float):
        state = self._rsi_state[symbol][tf]
        dq = self.candles[symbol][tf]
        if len(dq) < 2:
            return
        prev_close = dq[-2].close
        d = price - prev_close
        gain = d if d > 0 else 0
        loss = -d if d < 0 else 0
        period = 14
        avg_gain = (state.get("avg_gain", 0) * (period - 1) + gain) / period
        avg_loss = (state.get("avg_loss", 0) * (period - 1) + loss) / period
        if avg_loss == 0:
            rsi_val = 100.0
        else:
            rsi_val = 100 - 100 / (1 + avg_gain / avg_loss)
        self._rsi_state[symbol][tf] = {
            "value": rsi_val, "avg_gain": avg_gain, "avg_loss": avg_loss
        }

    # ── MACD signal state ──

    def _rebuild_macd_signal_state(self, symbol: str, tf: str):
        closes = [c.close for c in self.candles[symbol][tf]]
        if len(closes) < 30:
            self._macd_signal_state[symbol][tf] = 0.0
            return
        # Compute MACD line history
        macd_hist = []
        ema12 = closes[0]
        ema26 = closes[0]
        k12 = 2 / 13
        k26 = 2 / 27
        for p in closes:
            ema12 = p * k12 + ema12 * (1 - k12)
            ema26 = p * k26 + ema26 * (1 - k26)
            macd_hist.append(ema12 - ema26)
        # Signal line = EMA(9) of MACD
        self._macd_signal_state[symbol][tf] = _ema_full(macd_hist, 9)

    def _update_macd_signal_incremental(self, symbol: str, tf: str):
        ema_state = self._ema_state[symbol][tf]
        macd_line = ema_state.get(12, 0) - ema_state.get(26, 0)
        k = 2 / 10  # EMA(9) smoothing
        prev = self._macd_signal_state[symbol][tf]
        self._macd_signal_state[symbol][tf] = macd_line * k + prev * (1 - k)


# ══════════════════════════════════════════════════════════════
#  Pure math functions (stateless)
# ══════════════════════════════════════════════════════════════

def _sma(data: List[float], n: int) -> float:
    if len(data) < n:
        return data[-1] if data else 0
    return sum(data[-n:]) / n


def _std(data: List[float], n: int) -> float:
    if len(data) < n:
        return 0
    sl = data[-n:]
    m = sum(sl) / n
    return math.sqrt(sum((x - m) ** 2 for x in sl) / n)


def _ema_full(data: List[float], n: int) -> float:
    """Compute EMA over entire series. Uses SMA of first n values as seed."""
    if not data:
        return 0
    if len(data) <= n:
        return sum(data) / len(data)
    # Seed with SMA
    ema_val = sum(data[:n]) / n
    k = 2 / (n + 1)
    for p in data[n:]:
        ema_val = p * k + ema_val * (1 - k)
    return ema_val


def _atr(highs: List[float], lows: List[float], closes: List[float], n: int = 14) -> float:
    """Average True Range."""
    if len(closes) < n + 1:
        return 0
    trs = []
    for i in range(1, len(closes)):
        tr = max(
            highs[i] - lows[i],
            abs(highs[i] - closes[i - 1]),
            abs(lows[i] - closes[i - 1]),
        )
        trs.append(tr)
    if len(trs) < n:
        return sum(trs) / len(trs) if trs else 0
    # Wilder smoothing
    atr_val = sum(trs[:n]) / n
    for tr in trs[n:]:
        atr_val = (atr_val * (n - 1) + tr) / n
    return atr_val


def _adx(highs: List[float], lows: List[float], closes: List[float], n: int = 14) -> float:
    """Average Directional Index."""
    if len(closes) < n * 2:
        return 0
    plus_dm = []
    minus_dm = []
    trs = []
    for i in range(1, len(closes)):
        up = highs[i] - highs[i - 1]
        down = lows[i - 1] - lows[i]
        plus_dm.append(up if up > down and up > 0 else 0)
        minus_dm.append(down if down > up and down > 0 else 0)
        tr = max(highs[i] - lows[i], abs(highs[i] - closes[i - 1]), abs(lows[i] - closes[i - 1]))
        trs.append(tr)

    if len(trs) < n:
        return 0

    # Wilder smoothed
    atr_s = sum(trs[:n])
    pdm_s = sum(plus_dm[:n])
    mdm_s = sum(minus_dm[:n])

    dx_list = []
    for i in range(n, len(trs)):
        atr_s = atr_s - atr_s / n + trs[i]
        pdm_s = pdm_s - pdm_s / n + plus_dm[i]
        mdm_s = mdm_s - mdm_s / n + minus_dm[i]
        pdi = (pdm_s / atr_s * 100) if atr_s > 0 else 0
        mdi = (mdm_s / atr_s * 100) if atr_s > 0 else 0
        dx = abs(pdi - mdi) / (pdi + mdi) * 100 if (pdi + mdi) > 0 else 0
        dx_list.append(dx)

    if len(dx_list) < n:
        return sum(dx_list) / len(dx_list) if dx_list else 0

    adx_val = sum(dx_list[:n]) / n
    for dx in dx_list[n:]:
        adx_val = (adx_val * (n - 1) + dx) / n
    return adx_val
