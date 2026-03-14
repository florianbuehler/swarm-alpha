"""
Ensemble engine — weighted voting with Sharpe-based fitness
and correlation filter to prevent redundant signals.
"""

import math
import logging
from collections import deque
from typing import Dict, List, Optional, Tuple

from core import Signal, Action, Config

log = logging.getLogger("swarm.ensemble")


class EnsembleEngine:

    def __init__(self, config: Config, strategy_names: List[str]):
        self.config = config
        self.strategy_names = strategy_names
        n = len(strategy_names)
        self.returns: Dict[str, deque] = {
            s: deque(maxlen=config.fitness_window) for s in strategy_names
        }
        self.signal_history: Dict[str, deque] = {
            s: deque(maxlen=config.fitness_window) for s in strategy_names
        }
        self.weights: Dict[str, float] = {s: 1.0 / n for s in strategy_names}
        self.sharpe_ratios: Dict[str, float] = {s: 0.0 for s in strategy_names}
        self.tick_count = 0

    def record_return(self, strategy: str, ret: float, had_signal: bool = False):
        """Record return. Only non-zero entries (actual signals) count for Sharpe."""
        if strategy in self.returns and had_signal:
            self.returns[strategy].append(ret)

    def record_signal(self, strategy: str, action: Optional[Action]):
        val = 0
        if action == Action.BUY:
            val = 1
        elif action == Action.SELL:
            val = -1
        if strategy in self.signal_history:
            self.signal_history[strategy].append(val)

    def update_weights(self):
        self.tick_count += 1
        if self.tick_count < self.config.equal_weight_until:
            n = len(self.strategy_names)
            self.weights = {s: 1.0 / n for s in self.strategy_names}
            return

        for s in self.strategy_names:
            self.sharpe_ratios[s] = self._compute_sharpe(s)

        raw = {s: max(0.0, sr) for s, sr in self.sharpe_ratios.items()}
        corr_penalty = self._compute_correlation_penalties()
        for s, penalty in corr_penalty.items():
            raw[s] *= penalty

        # Ensure minimum weight so every strategy can still vote
        # (prevents the "only 1 voter" deadlock)
        MIN_WEIGHT = 0.05
        for s in raw:
            raw[s] = max(MIN_WEIGHT, raw[s])

        total = sum(raw.values())
        if total > 0:
            self.weights = {s: w / total for s, w in raw.items()}
        else:
            n = len(self.strategy_names)
            self.weights = {s: 1.0 / n for s in self.strategy_names}

    def evaluate(self, signals: Dict[str, Optional[Signal]]) -> Optional[Tuple[Action, float, Dict]]:
        buy_voters = 0
        sell_voters = 0
        buy_strength_sum = 0.0
        sell_strength_sum = 0.0
        buy_weighted = 0.0
        sell_weighted = 0.0
        details = {}

        for strategy, signal in signals.items():
            w = self.weights.get(strategy, 0)
            if signal is None:
                details[strategy] = {"action": "HOLD", "weight": round(w, 3)}
                continue
            if signal.action == Action.BUY:
                buy_voters += 1
                buy_strength_sum += signal.strength
                buy_weighted += w * signal.strength
                details[strategy] = {
                    "action": "BUY", "strength": round(signal.strength, 2),
                    "weight": round(w, 3), "contribution": round(w * signal.strength, 3),
                }
            elif signal.action == Action.SELL:
                sell_voters += 1
                sell_strength_sum += signal.strength
                sell_weighted += w * signal.strength
                details[strategy] = {
                    "action": "SELL", "strength": round(signal.strength, 2),
                    "weight": round(w, 3), "contribution": round(w * signal.strength, 3),
                }
            else:
                details[strategy] = {"action": "HOLD", "weight": round(w, 3)}

        min_voters = self.config.min_voters
        n_strategies = len(signals)

        # Primary criterion: enough strategies agree (voter count)
        # Secondary: average strength used as confidence score for sizing
        if buy_voters >= min_voters and buy_voters > sell_voters:
            avg_strength = buy_strength_sum / buy_voters
            confidence = avg_strength * (buy_voters / n_strategies)
            return (Action.BUY, confidence, details)

        if sell_voters >= min_voters and sell_voters > buy_voters:
            avg_strength = sell_strength_sum / sell_voters
            confidence = avg_strength * (sell_voters / n_strategies)
            return (Action.SELL, confidence, details)

        return None

    def _compute_sharpe(self, strategy: str) -> float:
        rets = list(self.returns[strategy])
        if len(rets) < 30:
            return 0.0
        mean = sum(rets) / len(rets)
        var = sum((r - mean) ** 2 for r in rets) / len(rets)
        std = math.sqrt(var) if var > 0 else 0.0001
        if std < 0.0001:
            std = 0.0001
        return (mean / std) * math.sqrt(105120)

    def _compute_correlation_penalties(self) -> Dict[str, float]:
        penalties = {s: 1.0 for s in self.strategy_names}
        names = self.strategy_names
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                corr = self._signal_correlation(names[i], names[j])
                if corr > self.config.correlation_threshold:
                    weaker = names[i] if self.sharpe_ratios[names[i]] < self.sharpe_ratios[names[j]] else names[j]
                    penalties[weaker] *= self.config.correlation_penalty
        return penalties

    def _signal_correlation(self, s1: str, s2: str) -> float:
        h1 = list(self.signal_history[s1])
        h2 = list(self.signal_history[s2])
        n = min(len(h1), len(h2))
        if n < 30:
            return 0.0
        h1, h2 = h1[-n:], h2[-n:]
        m1 = sum(h1) / n
        m2 = sum(h2) / n
        cov = sum((a - m1) * (b - m2) for a, b in zip(h1, h2)) / n
        std1 = math.sqrt(sum((a - m1) ** 2 for a in h1) / n)
        std2 = math.sqrt(sum((b - m2) ** 2 for b in h2) / n)
        if std1 < 0.001 or std2 < 0.001:
            return 0.0
        return cov / (std1 * std2)

    def get_ranking(self) -> List[Dict]:
        ranking = []
        for s in self.strategy_names:
            ranking.append({
                "strategy": s,
                "sharpe": round(self.sharpe_ratios[s], 2),
                "weight": round(self.weights[s], 3),
                "signals": len(self.returns[s]),
            })
        ranking.sort(key=lambda x: -x["weight"])
        return ranking
