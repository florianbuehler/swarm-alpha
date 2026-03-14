"""
Shared types, config loader, and constants for SWARM v2.
"""

import os
import yaml
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional


class Action(Enum):
    BUY = "BUY"
    SELL = "SELL"
    HOLD = "HOLD"


@dataclass
class Signal:
    action: Action
    strength: float  # 0.0 to 1.0
    strategy: str
    symbol: str
    meta: Dict = field(default_factory=dict)


@dataclass
class Candle:
    timestamp: int  # ms
    open: float
    high: float
    low: float
    close: float
    volume: float
    is_closed: bool = True


@dataclass
class Position:
    symbol: str
    qty: float
    weighted_entry: float
    entries: List[Dict] = field(default_factory=list)  # [{price, qty, time, strategy}]
    unrealized_pnl: float = 0.0

    @property
    def value(self) -> float:
        return self.qty * self.weighted_entry

    def add_entry(self, price: float, qty: float, time: str, strategy: str):
        old_cost = self.qty * self.weighted_entry
        new_cost = qty * price
        self.qty += qty
        self.weighted_entry = (old_cost + new_cost) / self.qty if self.qty > 0 else 0
        self.entries.append({
            "price": price, "qty": qty, "time": time, "strategy": strategy
        })

    def current_value(self, price: float) -> float:
        return self.qty * price

    def pnl(self, price: float) -> float:
        return (price - self.weighted_entry) * self.qty

    def pnl_pct(self, price: float) -> float:
        if self.weighted_entry <= 0:
            return 0.0
        return (price / self.weighted_entry - 1) * 100


@dataclass
class SymbolConfig:
    pair: str
    base: str
    quote: str
    slippage_bps: int
    min_qty: float
    qty_precision: int


@dataclass
class Config:
    symbols: List[SymbolConfig]
    fee_taker: float
    fee_maker: float
    bnb_discount: bool
    max_exposure: float
    entry_size: float
    max_drawdown: float
    max_trades_per_day: int
    stop_loss: float
    take_profit: float
    trailing_stop_activate: float
    trailing_stop_distance: float
    consensus_threshold: float
    min_voters: int
    fitness_window: int
    correlation_threshold: float
    correlation_penalty: float
    equal_weight_until: int
    signal_tf: str
    context_tf: str
    warmup_signal_days: int
    warmup_context_days: int
    capital: float
    testnet: bool
    base_url: str
    ws_url: str
    api_key: str
    api_secret: str
    state_file: str
    trade_log: str
    save_interval: int
    ranking_interval: int
    log_level: str

    @property
    def effective_taker_fee(self) -> float:
        fee = self.fee_taker
        if self.bnb_discount:
            fee *= 0.75
        return fee

    def get_symbol(self, pair: str) -> Optional[SymbolConfig]:
        for s in self.symbols:
            if s.pair == pair:
                return s
        return None


def load_config(path: str = "config.yaml", overrides: Dict = None) -> Config:
    """Load config from YAML file with optional CLI overrides."""
    with open(path, "r") as f:
        raw = yaml.safe_load(f)

    overrides = overrides or {}

    symbols = []
    for s in raw["symbols"]:
        symbols.append(SymbolConfig(
            pair=s["pair"], base=s["base"], quote=s["quote"],
            slippage_bps=s["slippage_bps"], min_qty=s["min_qty"],
            qty_precision=s["qty_precision"],
        ))

    api_key = (overrides.get("api_key")
               or raw["binance"].get("api_key")
               or os.environ.get("BINANCE_TESTNET_KEY", ""))
    api_secret = (overrides.get("api_secret")
                  or raw["binance"].get("api_secret")
                  or os.environ.get("BINANCE_TESTNET_SECRET", ""))

    return Config(
        symbols=symbols,
        fee_taker=raw["fees"]["taker"],
        fee_maker=raw["fees"]["maker"],
        bnb_discount=raw["fees"]["bnb_discount"],
        max_exposure=raw["risk"]["max_exposure"],
        entry_size=raw["risk"]["entry_size"],
        max_drawdown=overrides.get("max_drawdown", raw["risk"]["max_drawdown"]),
        max_trades_per_day=raw["risk"]["max_trades_per_day"],
        stop_loss=raw["risk"]["stop_loss"],
        take_profit=raw["risk"]["take_profit"],
        trailing_stop_activate=raw["risk"]["trailing_stop_activate"],
        trailing_stop_distance=raw["risk"]["trailing_stop_distance"],
        consensus_threshold=raw["ensemble"]["consensus_threshold"],
        min_voters=raw["ensemble"]["min_voters"],
        fitness_window=raw["ensemble"]["fitness_window"],
        correlation_threshold=raw["ensemble"]["correlation_threshold"],
        correlation_penalty=raw["ensemble"]["correlation_penalty"],
        equal_weight_until=raw["ensemble"]["equal_weight_until"],
        signal_tf=raw["timeframes"]["signal"],
        context_tf=raw["timeframes"]["context"],
        warmup_signal_days=raw["warmup"]["signal_days"],
        warmup_context_days=raw["warmup"]["context_days"],
        capital=overrides.get("capital", raw["capital"]),
        testnet=raw["binance"]["testnet"],
        base_url=raw["binance"]["base_url"],
        ws_url=raw["binance"]["ws_url"],
        api_key=api_key,
        api_secret=api_secret,
        state_file=raw["persistence"]["state_file"],
        trade_log=raw["persistence"]["trade_log"],
        save_interval=raw["persistence"]["save_interval"],
        ranking_interval=raw["logging"]["ranking_interval"],
        log_level=raw["logging"]["level"],
    )
