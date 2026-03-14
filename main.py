#!/usr/bin/env python3
"""
SWARM v2 — Ensemble-Based Algorithmic Trading System

Usage:
    python main.py                              # Default config
    python main.py --capital 10000              # Custom capital
    python main.py --api-key KEY --api-secret S # With Testnet keys
    python main.py --emergency-close            # Close all positions
"""

import sys
import os
import time
import signal
import argparse
import logging
import threading
from typing import Dict, List, Optional
from datetime import datetime, timezone

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from core import Config, Action, Signal, Candle, load_config
from market.store import MarketStore
from market.feed import BinanceFeed
from strategies.base import BaseStrategy
from strategies.trend_follow import TrendFollow
from strategies.mean_reversion import MeanReversion
from strategies.breakout import Breakout
from strategies.multi_timeframe import MultiTimeframe
from ensemble.engine import EnsembleEngine
from execution.fee_model import FeeModel
from execution.risk import RiskManager
from execution.executor import BinanceExecutor
from journal.logger import Journal

# ── Logging setup ──
C_RESET = "\033[0m"
C_RED = "\033[91m"
C_GREEN = "\033[92m"
C_YELLOW = "\033[93m"
C_CYAN = "\033[96m"
C_DIM = "\033[2m"
C_BOLD = "\033[1m"


def setup_logging(level: str = "INFO"):
    fmt = "%(asctime)s %(message)s"
    datefmt = "%H:%M:%S"
    logging.basicConfig(level=getattr(logging, level), format=fmt, datefmt=datefmt)
    # Suppress noisy libraries
    logging.getLogger("websocket").setLevel(logging.WARNING)
    logging.getLogger("urllib3").setLevel(logging.WARNING)


log = logging.getLogger("swarm")


def color_pnl(val: float) -> str:
    if val > 0:
        return f"{C_GREEN}+${val:,.2f}{C_RESET}"
    elif val < 0:
        return f"{C_RED}${val:,.2f}{C_RESET}"
    return f"${val:,.2f}"


def color_pct(val: float) -> str:
    if val > 0:
        return f"{C_GREEN}+{val:.2f}%{C_RESET}"
    elif val < 0:
        return f"{C_RED}{val:.2f}%{C_RESET}"
    return f"{val:.2f}%"


def bar(pct: float, width: int = 10) -> str:
    pct = max(0, min(100, pct))
    filled = int(pct / 100 * width)
    return "\u2588" * filled + "\u2591" * (width - filled)


class SwarmBot:
    """Main bot orchestrator."""

    def __init__(self, config: Config):
        self.config = config
        self.store = MarketStore()
        self.feed = BinanceFeed(config)
        self.fee_model = FeeModel(config)
        self.risk = RiskManager(config)
        self.executor = BinanceExecutor(config)
        self.journal = Journal(config)

        # Init strategies
        self.strategies: List[BaseStrategy] = [
            TrendFollow(),
            MeanReversion(),
            Breakout(),
            MultiTimeframe(),
        ]
        strategy_names = [s.name() for s in self.strategies]
        self.ensemble = EnsembleEngine(config, strategy_names)

        # State
        self.tick = 0
        self.prices: Dict[str, float] = {}
        self._running = False
        self._candle_lock = threading.Lock()
        self._pending_closed_candles: List[tuple] = []

    def run(self):
        """Main entry point."""
        self._running = True
        print(f"\n{C_CYAN}{C_BOLD}  SWARM v2{C_RESET} — Ensemble Trading System")
        print(f"{C_CYAN}  {'='*55}{C_RESET}")

        # Init market store
        symbols = [s.pair for s in self.config.symbols]
        timeframes = [self.config.signal_tf, self.config.context_tf]
        for sym in symbols:
            self.store.init_symbol(sym, timeframes)

        # Load existing state
        self._load_state()

        # Connect to testnet
        if self.config.api_key and self.config.api_secret:
            print(f"  Connecting to Binance Testnet...")
            if self.executor.connect():
                print(f"{C_GREEN}  Connected{C_RESET}")
            else:
                print(f"{C_YELLOW}  Testnet not available — simulation mode{C_RESET}")
        else:
            print(f"  No API keys — simulation mode (set BINANCE_TESTNET_KEY/SECRET)")

        # Warmup with historical data
        self._warmup(symbols, timeframes)

        # Start WebSocket
        print(f"  Starting live data feed...")
        self.feed.start_websocket(symbols, timeframes, self._on_candle)
        time.sleep(2)  # Let WS connect

        print(f"{C_GREEN}  Ready — processing signals{C_RESET}")
        print(f"  Trade log: {self.config.trade_log}")
        print(f"  State file: {self.config.state_file}")
        print(f"  Ctrl+C to stop | Ctrl+\\ for emergency close\n")

        # Main loop
        try:
            while self._running:
                self._process_pending_candles()
                time.sleep(0.5)
        except KeyboardInterrupt:
            self._shutdown()

    def _warmup(self, symbols: List[str], timeframes: List[str]):
        """Load historical candles for warmup."""
        print(f"  Loading historical data...")
        for sym in symbols:
            # Signal timeframe
            candles = self.feed.fetch_historical(
                sym, self.config.signal_tf, self.config.warmup_signal_days
            )
            if candles:
                self.store.add_candles(sym, self.config.signal_tf, candles)
                self.prices[sym] = candles[-1].close
                print(f"    {sym} {self.config.signal_tf}: {len(candles)} candles "
                      f"(${candles[-1].close:,.2f})")

            # Context timeframe
            candles = self.feed.fetch_historical(
                sym, self.config.context_tf, self.config.warmup_context_days
            )
            if candles:
                self.store.add_candles(sym, self.config.context_tf, candles)
                print(f"    {sym} {self.config.context_tf}: {len(candles)} candles")

            time.sleep(0.3)

    def _on_candle(self, symbol: str, timeframe: str, candle: Candle):
        """WebSocket callback — thread-safe candle ingestion."""
        with self._candle_lock:
            # Always update store with latest data
            if candle.is_closed:
                self._pending_closed_candles.append((symbol, timeframe, candle))
            # Update live price
            self.prices[symbol] = candle.close

    def _process_pending_candles(self):
        """Process closed candles — batch all symbols into one tick."""
        with self._candle_lock:
            pending = list(self._pending_closed_candles)
            self._pending_closed_candles.clear()

        if not pending:
            return

        # First pass: ingest all candles into the store
        signal_symbols = []
        for symbol, timeframe, candle in pending:
            self.store.add_candle(symbol, timeframe, candle)
            if timeframe == self.config.signal_tf and symbol not in signal_symbols:
                signal_symbols.append(symbol)

        # Second pass: if any signal-timeframe candles closed, run ONE tick
        if signal_symbols:
            self._on_tick(signal_symbols)

    def _on_tick(self, symbols: List[str]):
        """Run strategy pipeline for all symbols in a single tick."""
        self.tick += 1
        ts = time.strftime("%H:%M:%S")

        # ── Header ──
        prices_str = "  ".join(f"{s}=${self.prices.get(s, 0):,.2f}"
                              for s in [sym.pair for sym in self.config.symbols]
                              if s in self.prices)
        print(f"\n{C_CYAN}[{ts}] {'='*6} Tick #{self.tick} {'='*35}{C_RESET}")
        print(f"[{ts}] {prices_str}")

        # ── Process each symbol ──
        all_signals: Dict[str, Dict[str, Optional[Signal]]] = {}

        for symbol in symbols:
            signal_ind = self.store.get_indicators(symbol, self.config.signal_tf)
            context_ind = self.store.get_indicators(symbol, self.config.context_tf)

            if signal_ind is None:
                continue

            price = signal_ind.price
            self.prices[symbol] = price

            # Collect signals from all strategies
            signals: Dict[str, Optional[Signal]] = {}
            for strat in self.strategies:
                min_candles = strat.required_candles()
                if self.store.candle_count(symbol, self.config.signal_tf) < min_candles:
                    signals[strat.name()] = None
                    continue
                try:
                    sig = strat.generate_signal(symbol, signal_ind, context_ind)
                    signals[strat.name()] = sig
                except Exception as e:
                    log.error(f"Strategy {strat.name()} error: {e}")
                    signals[strat.name()] = None

            all_signals[symbol] = signals

            # Record signals for ensemble tracking
            for name, sig in signals.items():
                action = sig.action if sig else None
                self.ensemble.record_signal(name, action)
                ret = (price - signal_ind.prev_price) / signal_ind.prev_price if signal_ind.prev_price > 0 else 0
                if action == Action.BUY:
                    self.ensemble.record_return(name, ret, had_signal=True)
                elif action == Action.SELL:
                    self.ensemble.record_return(name, -ret, had_signal=True)

            # Print signals for this symbol
            for name, sig in signals.items():
                if sig is None:
                    print(f"[{ts}] SIGNAL  {symbol}  {name:<14} {C_DIM}\u2014  (no signal){C_RESET}")
                elif sig.action == Action.BUY:
                    print(f"[{ts}] SIGNAL  {symbol}  {name:<14} "
                          f"{C_GREEN}BUY   strength={sig.strength:.2f}{C_RESET}")
                elif sig.action == Action.SELL:
                    print(f"[{ts}] SIGNAL  {symbol}  {name:<14} "
                          f"{C_RED}SELL  strength={sig.strength:.2f}{C_RESET}")

        # ── Update ensemble weights (once per tick) ──
        self.ensemble.update_weights()

        # ── Check exits: stop-loss, take-profit, trailing-stop ──
        exits = self.risk.check_exits(self.prices)
        for exit_sym, exit_reason in exits:
            self._execute_sell(exit_sym, exit_reason)

        # ── Check drawdown ──
        self.risk.check_drawdown()

        # ── Evaluate ensemble consensus per symbol ──
        for symbol, signals in all_signals.items():
            result = self.ensemble.evaluate(signals)
            if result:
                action, score, details = result
                if action == Action.BUY:
                    self._execute_buy(symbol, score, details)
                elif action == Action.SELL:
                    self._execute_sell(symbol, "ENSEMBLE", score, details)

        # ── Portfolio summary (once per tick) ──
        status = self.risk.get_status(self.prices)
        print(f"[{ts}] PORTFOLIO  ${status['portfolio_value']:,.2f}  "
              f"exp={status['exposure_pct']:.0f}%  "
              f"P&L={color_pnl(status['realized_pnl'])} "
              f"({color_pct(status['total_return_pct'])})  "
              f"DD={status['max_drawdown_pct']:.1f}%")
        if status["paused"]:
            print(f"[{ts}] {C_RED}{C_BOLD}  *** BOT PAUSED ***{C_RESET}")

        # ── Periodic ranking display ──
        if self.tick % self.config.ranking_interval == 0:
            self._print_ranking()

        # ── Save state periodically ──
        if self.tick % self.config.save_interval == 0:
            self._save_state()

    def _execute_buy(self, symbol: str, score: float, details: Dict):
        """Execute a buy order through the full pipeline."""
        sym_cfg = self.config.get_symbol(symbol)
        if sym_cfg is None:
            return

        entry_usd = self.risk.entry_size_usd()
        allowed, reason = self.risk.can_open(symbol, entry_usd)
        if not allowed:
            log.info(f"  BUY blocked: {reason}")
            return

        price = self.prices.get(symbol, 0)
        if price <= 0:
            return

        # Calculate with fees
        calc = self.fee_model.calculate_buy(entry_usd, price, sym_cfg)
        qty = calc["qty"]
        fee = calc["fee_usd"]

        if qty <= sym_cfg.min_qty:
            return

        # Record in risk manager
        voters = [k for k, v in details.items() if v.get("action") == "BUY"]
        self.risk.open_position(symbol, qty, calc["exec_price"], fee, ",".join(voters))

        # Execute on testnet
        testnet_result = {}
        if self.executor.connected:
            testnet_result = self.executor.market_buy(symbol, entry_usd, sym_cfg,
                                                      reason=f"ENS {score:.2f}")

        # Log trade
        trade = {
            "action": "BUY", "symbol": symbol,
            "price": round(price, 2), "exec_price": round(calc["exec_price"], 2),
            "qty": qty, "value_usd": round(entry_usd, 2),
            "fee_usd": round(fee, 2),
            "ensemble_score": round(score, 3),
            "voters": voters,
            "details": details,
            "exposure_after": round(self.risk.exposure_pct(self.prices) * 100, 1),
            "testnet": testnet_result.get("status", "SIM"),
        }
        self.journal.log_trade(trade)

        # Print
        exp = self.risk.exposure_pct(self.prices) * 100
        print(f"  {C_GREEN}TRADE   {symbol} BUY {qty} @ ${price:,.2f}  "
              f"fee=${fee:.2f}  exposure={exp:.0f}%{C_RESET}")

    def _execute_sell(self, symbol: str, reason: str = "ENSEMBLE",
                      score: float = 0, details: Dict = None):
        """Execute a sell — close entire position."""
        sym_cfg = self.config.get_symbol(symbol)
        if sym_cfg is None:
            return

        allowed, msg = self.risk.can_close(symbol)
        if not allowed:
            return

        pos = self.risk.positions[symbol]
        price = self.prices.get(symbol, 0)
        if price <= 0:
            return

        # Calculate proceeds
        calc = self.fee_model.calculate_sell(pos.qty, price, sym_cfg)
        fee = calc["fee_usd"]
        net = calc["net_value"]

        # Record in risk manager
        result = self.risk.close_position(symbol, net, fee, calc["exec_price"])

        # Execute on testnet
        testnet_result = {}
        if self.executor.connected:
            testnet_result = self.executor.market_sell(symbol, pos.qty, sym_cfg,
                                                       reason=reason)

        # Log trade
        trade = {
            "action": reason, "symbol": symbol,
            "price": round(price, 2), "exec_price": round(calc["exec_price"], 2),
            "qty": pos.qty, "net_value": round(net, 2),
            "fee_usd": round(fee, 2),
            "pnl_usd": result.get("pnl_usd", 0),
            "pnl_pct": result.get("pnl_pct", 0),
            "entry_price": result.get("entry", 0),
            "entries_count": result.get("entries", 1),
            "ensemble_score": round(score, 3),
            "details": details or {},
            "testnet": testnet_result.get("status", "SIM"),
        }
        self.journal.log_trade(trade)

        pnl = result.get("pnl_usd", 0)
        pnl_pct = result.get("pnl_pct", 0)
        color = C_GREEN if pnl >= 0 else C_RED
        print(f"  {color}TRADE   {symbol} {reason} {pos.qty} @ ${price:,.2f}  "
              f"P&L={color_pnl(pnl)} ({color_pct(pnl_pct)})  fee=${fee:.2f}{C_RESET}")

    def _print_ranking(self):
        """Print strategy ranking."""
        ranking = self.ensemble.get_ranking()
        ts = time.strftime("%H:%M:%S")
        print(f"[{ts}] {C_CYAN}\u2500\u2500 Strategy ranking "
              f"\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500"
              f"\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500{C_RESET}")
        for i, r in enumerate(ranking):
            w_pct = r["weight"] * 100
            print(f"           #{i+1}  {r['strategy']:<14} "
                  f"Sharpe {r['sharpe']:>6.2f}  "
                  f"w={r['weight']:.3f}  [{bar(w_pct)}]")

    def _save_state(self):
        """Persist current state."""
        state = {
            "tick": self.tick,
            "risk": self.risk.get_status(self.prices),
            "ensemble_weights": self.ensemble.weights,
            "ensemble_sharpe": self.ensemble.sharpe_ratios,
            "prices": self.prices,
            "capital": self.risk.capital,
            "positions": {
                s: {
                    "qty": p.qty,
                    "weighted_entry": p.weighted_entry,
                    "entries": p.entries,
                }
                for s, p in self.risk.positions.items() if p.qty > 0
            },
        }
        self.journal.save_state(state)

    def _load_state(self):
        """Restore state from disk."""
        state = self.journal.load_state()
        if state is None:
            return

        self.tick = state.get("tick", 0)

        # Restore capital
        if "capital" in state:
            self.risk.capital = state["capital"]
            self.risk.start_capital = self.config.capital

        # Restore positions
        from core import Position
        for sym, pos_data in state.get("positions", {}).items():
            pos = Position(
                symbol=sym,
                qty=pos_data["qty"],
                weighted_entry=pos_data["weighted_entry"],
                entries=pos_data.get("entries", []),
            )
            self.risk.positions[sym] = pos

        # Restore ensemble weights
        for name, w in state.get("ensemble_weights", {}).items():
            if name in self.ensemble.weights:
                self.ensemble.weights[name] = w

        log.info(f"Restored state from tick #{self.tick}")

    def _shutdown(self):
        """Graceful shutdown."""
        print(f"\n{C_CYAN}{'='*55}{C_RESET}")
        print(f"{C_CYAN}  SWARM v2 — Session ended{C_RESET}")
        print(f"{C_CYAN}{'='*55}{C_RESET}\n")

        self._running = False
        self.feed.stop_websocket()
        self._save_state()

        # Final summary
        status = self.risk.get_status(self.prices)
        pnl_color = C_GREEN if status["realized_pnl"] >= 0 else C_RED

        print(f"  Portfolio:    ${status['portfolio_value']:,.2f}")
        print(f"  P&L:          {pnl_color}${status['realized_pnl']:+,.2f} "
              f"({status['total_return_pct']:+.2f}%){C_RESET}")
        print(f"  Trades:       {status['trades']}")
        print(f"  Win rate:     {status['win_rate']:.0f}%")
        print(f"  Total fees:   ${status['total_fees']:,.2f}")
        print(f"  Max drawdown: {status['max_drawdown_pct']:.1f}%")

        if status["positions"]:
            print(f"\n  Open positions:")
            for sym, pos in status["positions"].items():
                print(f"    {sym}: {pos['qty']} @ ${pos['entry']:,.2f} "
                      f"({pos['entries']} entries)")

        if self.executor.connected:
            ts = self.executor.get_status()
            print(f"\n  Testnet: USDT=${ts['usdt']:,.2f}  "
                  f"BTC={ts['btc']:.6f}  ETH={ts['eth']:.4f}")

        print(f"\n  State:  {self.config.state_file}")
        print(f"  Trades: {self.config.trade_log}")
        print(f"{C_CYAN}{'='*55}{C_RESET}\n")


def main():
    parser = argparse.ArgumentParser(description="SWARM v2 — Ensemble Trading System")
    parser.add_argument("--config", type=str, default="config.yaml",
                        help="Path to config file")
    parser.add_argument("--capital", type=float, default=None,
                        help="Starting capital (overrides config)")
    parser.add_argument("--api-key", type=str, default=None,
                        help="Binance Testnet API key")
    parser.add_argument("--api-secret", type=str, default=None,
                        help="Binance Testnet API secret")
    parser.add_argument("--emergency-close", action="store_true",
                        help="Close all testnet positions and exit")
    parser.add_argument("--unpause", action="store_true",
                        help="Reset drawdown pause and continue")
    args = parser.parse_args()

    # Build overrides
    overrides = {}
    if args.capital:
        overrides["capital"] = args.capital
    if args.api_key:
        overrides["api_key"] = args.api_key
    if args.api_secret:
        overrides["api_secret"] = args.api_secret

    # Find config file
    config_path = args.config
    if not os.path.exists(config_path):
        script_dir = os.path.dirname(os.path.abspath(__file__))
        config_path = os.path.join(script_dir, "config.yaml")

    config = load_config(config_path, overrides)
    setup_logging(config.log_level)

    # Emergency close mode
    if args.emergency_close:
        executor = BinanceExecutor(config)
        if executor.connect():
            results = executor.emergency_close_all()
            for r in results:
                print(f"  {r}")
            print("  Emergency close complete.")
        else:
            print("  Could not connect to testnet.")
        return

    # Run bot
    bot = SwarmBot(config)

    # Handle SIGQUIT (Ctrl+\) for emergency close
    def emergency_handler(signum, frame):
        print(f"\n{C_RED}EMERGENCY CLOSE{C_RESET}")
        if bot.executor.connected:
            bot.executor.emergency_close_all()
        bot._running = False
        sys.exit(1)

    if hasattr(signal, "SIGQUIT"):
        signal.signal(signal.SIGQUIT, emergency_handler)

    if args.unpause:
        bot.risk.unpause()

    bot.run()


if __name__ == "__main__":
    main()
