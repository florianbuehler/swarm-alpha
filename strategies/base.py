"""Base strategy interface. All strategies must implement this ABC."""

from abc import ABC, abstractmethod
from typing import Optional
from core import Signal
from market.store import Indicators


class BaseStrategy(ABC):

    @abstractmethod
    def name(self) -> str:
        ...

    @abstractmethod
    def generate_signal(self, symbol: str, signal_ind: Indicators,
                        context_ind: Optional[Indicators] = None) -> Optional[Signal]:
        ...

    @abstractmethod
    def required_candles(self) -> int:
        ...
