"""
Multi-Timeframe Momentum — 1h context + 5m timing.

Key change: the 1h context BOOSTS signals but doesn't BLOCK them.
A 5m signal aligned with 1h trend gets full strength.
A 5m signal against 1h trend gets reduced strength (but still fires).
This prevents the old problem where bullish 5m + bearish 1h = zero signals.
"""

from typing import Optional
from core import Signal, Action
from market.store import Indicators
from strategies.base import BaseStrategy


class MultiTimeframe(BaseStrategy):

    def name(self) -> str:
        return "multi_tf"

    def required_candles(self) -> int:
        return 50

    def generate_signal(self, symbol: str, signal_ind: Indicators,
                        context_ind: Optional[Indicators] = None) -> Optional[Signal]:
        sig = signal_ind

        # Determine 5m signal from MACD + RSI
        has_buy_signal = sig.macd_hist > 0 and sig.rsi_14 < 55
        has_sell_signal = sig.macd_hist < 0 and sig.rsi_14 > 45

        if not has_buy_signal and not has_sell_signal:
            return None

        # Context alignment bonus/penalty
        ctx_multiplier = 1.0
        ctx_trend = "none"
        if context_ind is not None:
            if context_ind.ema_9 > context_ind.ema_21:
                ctx_trend = "bullish"
                if has_buy_signal:
                    ctx_multiplier = 1.3  # aligned — boost
                else:
                    ctx_multiplier = 0.5  # against context — dampen
            elif context_ind.ema_9 < context_ind.ema_21:
                ctx_trend = "bearish"
                if has_sell_signal:
                    ctx_multiplier = 1.3
                else:
                    ctx_multiplier = 0.5

        if has_buy_signal:
            # Strength from RSI distance (lower RSI = better buy)
            rsi_strength = max(0.1, (55 - sig.rsi_14) / 30)
            macd_strength = min(0.4, abs(sig.macd_hist / sig.price * 800)) if sig.price > 0 else 0.1
            strength = min(1.0, (rsi_strength + macd_strength) * ctx_multiplier)
            return Signal(
                action=Action.BUY, strength=max(0.1, strength),
                strategy=self.name(), symbol=symbol,
                meta={"ctx": ctx_trend, "rsi": round(sig.rsi_14, 1)},
            )

        if has_sell_signal:
            rsi_strength = max(0.1, (sig.rsi_14 - 45) / 30)
            macd_strength = min(0.4, abs(sig.macd_hist / sig.price * 800)) if sig.price > 0 else 0.1
            strength = min(1.0, (rsi_strength + macd_strength) * ctx_multiplier)
            return Signal(
                action=Action.SELL, strength=max(0.1, strength),
                strategy=self.name(), symbol=symbol,
                meta={"ctx": ctx_trend, "rsi": round(sig.rsi_14, 1)},
            )

        return None
