"""
Breakout — Donchian Channel proximity + ATR sizing.
Instead of requiring exact cross-over moment (which is a single tick),
triggers when price is within ATR distance of channel boundary with momentum.
"""

from typing import Optional
from core import Signal, Action
from market.store import Indicators
from strategies.base import BaseStrategy


class Breakout(BaseStrategy):

    def name(self) -> str:
        return "breakout"

    def required_candles(self) -> int:
        return 30

    def generate_signal(self, symbol: str, signal_ind: Indicators,
                        context_ind: Optional[Indicators] = None) -> Optional[Signal]:
        ind = signal_ind

        if ind.atr_14 <= 0 or ind.donchian_high <= 0 or ind.donchian_low <= 0:
            return None

        price = ind.price
        dc_range = ind.donchian_high - ind.donchian_low
        if dc_range <= 0:
            return None

        # Position relative to channel: 0 = at low, 1 = at high
        channel_pos = (price - ind.donchian_low) / dc_range

        # ATR risk factor for sizing
        atr_pct = ind.atr_14 / price if price > 0 else 0
        atr_factor = max(0.3, 1.0 - atr_pct * 15)

        # BUY: price in top 10% of channel + MACD positive (momentum confirms)
        if channel_pos > 0.90 and ind.macd_hist > 0:
            strength = min(1.0, (channel_pos - 0.90) * 5 + 0.3) * atr_factor
            return Signal(
                action=Action.BUY, strength=max(0.1, strength),
                strategy=self.name(), symbol=symbol,
                meta={"channel_pos": round(channel_pos, 3), "atr_factor": round(atr_factor, 2)},
            )

        # SELL: price in bottom 10% of channel + MACD negative
        if channel_pos < 0.10 and ind.macd_hist < 0:
            strength = min(1.0, (0.10 - channel_pos) * 5 + 0.3) * atr_factor
            return Signal(
                action=Action.SELL, strength=max(0.1, strength),
                strategy=self.name(), symbol=symbol,
                meta={"channel_pos": round(channel_pos, 3), "atr_factor": round(atr_factor, 2)},
            )

        return None
