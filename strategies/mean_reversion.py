"""
Mean Reversion — RSI extremes + Bollinger proximity.
Loosened thresholds: RSI 35/65 instead of 30/70, and price near BB instead of beyond.
"""

from typing import Optional
from core import Signal, Action
from market.store import Indicators
from strategies.base import BaseStrategy


class MeanReversion(BaseStrategy):

    RSI_OVERSOLD = 38
    RSI_OVERBOUGHT = 62
    MIN_BB_WIDTH = 0.015  # lowered from 0.03

    def name(self) -> str:
        return "mean_revert"

    def required_candles(self) -> int:
        return 30

    def generate_signal(self, symbol: str, signal_ind: Indicators,
                        context_ind: Optional[Indicators] = None) -> Optional[Signal]:
        ind = signal_ind

        if ind.bb_width < self.MIN_BB_WIDTH:
            return None

        price = ind.price
        bb_range = ind.bb_upper - ind.bb_lower
        if bb_range <= 0:
            return None

        # How far into the lower/upper zone (0 = at mid, 1 = at band)
        position_in_band = (price - ind.bb_mid) / (bb_range / 2) if bb_range > 0 else 0

        # BUY: price in lower 30% of bands AND RSI oversold
        if position_in_band < -0.7 and ind.rsi_14 < self.RSI_OVERSOLD:
            rsi_strength = (self.RSI_OVERSOLD - ind.rsi_14) / self.RSI_OVERSOLD
            bb_strength = min(1.0, abs(position_in_band) - 0.7) * 3
            strength = min(1.0, rsi_strength * 0.5 + bb_strength * 0.5)
            return Signal(
                action=Action.BUY, strength=max(0.1, strength),
                strategy=self.name(), symbol=symbol,
                meta={"rsi": round(ind.rsi_14, 1), "bb_pos": round(position_in_band, 2)},
            )

        # SELL: price in upper 30% of bands AND RSI overbought
        if position_in_band > 0.7 and ind.rsi_14 > self.RSI_OVERBOUGHT:
            rsi_strength = (ind.rsi_14 - self.RSI_OVERBOUGHT) / (100 - self.RSI_OVERBOUGHT)
            bb_strength = min(1.0, (position_in_band - 0.7)) * 3
            strength = min(1.0, rsi_strength * 0.5 + bb_strength * 0.5)
            return Signal(
                action=Action.SELL, strength=max(0.1, strength),
                strategy=self.name(), symbol=symbol,
                meta={"rsi": round(ind.rsi_14, 1), "bb_pos": round(position_in_band, 2)},
            )

        return None
