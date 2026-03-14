"""
Trend Following — EMA crossover with ADX filter.
Lowered thresholds for more signal generation while keeping trend confirmation.
"""

from typing import Optional
from core import Signal, Action
from market.store import Indicators
from strategies.base import BaseStrategy


class TrendFollow(BaseStrategy):

    ADX_THRESHOLD = 20
    EMA_MARGIN = 0.0005  # 0.05%

    def name(self) -> str:
        return "trend_follow"

    def required_candles(self) -> int:
        return 50

    def generate_signal(self, symbol: str, signal_ind: Indicators,
                        context_ind: Optional[Indicators] = None) -> Optional[Signal]:
        ind = signal_ind

        if ind.adx_14 < self.ADX_THRESHOLD:
            return None

        ema_fast = ind.ema_9
        ema_slow = ind.ema_21
        if ema_slow <= 0:
            return None

        spread = (ema_fast - ema_slow) / ema_slow

        if spread > self.EMA_MARGIN:
            strength = min(1.0, (ind.adx_14 - self.ADX_THRESHOLD) / 30 * 0.5
                          + min(spread * 40, 0.5))
            return Signal(
                action=Action.BUY, strength=max(0.1, strength),
                strategy=self.name(), symbol=symbol,
                meta={"adx": round(ind.adx_14, 1)},
            )
        elif spread < -self.EMA_MARGIN:
            strength = min(1.0, (ind.adx_14 - self.ADX_THRESHOLD) / 30 * 0.5
                          + min(-spread * 40, 0.5))
            return Signal(
                action=Action.SELL, strength=max(0.1, strength),
                strategy=self.name(), symbol=symbol,
                meta={"adx": round(ind.adx_14, 1)},
            )
        return None
