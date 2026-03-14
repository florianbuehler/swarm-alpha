#!/usr/bin/env python3
"""
SWARM v2 — Backtesting Engine

Simulates the full trading pipeline on historical data using the exact same
strategies, ensemble, fee model, and risk manager as the live bot.

Usage:
    python backtest.py                          # Default: 30 days
    python backtest.py --days 90                # 90 days back
    python backtest.py --days 180 --capital 10000
    python backtest.py --output backtest_results.json
"""

import sys
import os
import time
import json
import argparse
import logging
from typing import Dict, List, Optional
from datetime import datetime, timezone

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from core import Config, Action, Signal, Candle, Position, load_config
from market.store import MarketStore
from market.feed import BinanceFeed
from strategies.trend_follow import TrendFollow
from strategies.mean_reversion import MeanReversion
from strategies.breakout import Breakout
from strategies.multi_timeframe import MultiTimeframe
from ensemble.engine import EnsembleEngine
from execution.fee_model import FeeModel
from execution.risk import RiskManager

# ── Colors ──
C_RESET = "\033[0m"
C_RED = "\033[91m"
C_GREEN = "\033[92m"
C_YELLOW = "\033[93m"
C_CYAN = "\033[96m"
C_DIM = "\033[2m"
C_BOLD = "\033[1m"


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


def bar(pct: float, width: int = 20) -> str:
    pct = max(0, min(100, pct))
    filled = int(pct / 100 * width)
    return "\u2588" * filled + "\u2591" * (width - filled)


class Backtester:

    def __init__(self, config: Config, days: int):
        self.config = config
        self.days = days
        self.store = MarketStore()
        self.feed = BinanceFeed(config)
        self.fee_model = FeeModel(config)
        self.risk = RiskManager(config)

        self.strategies = [
            TrendFollow(),
            MeanReversion(),
            Breakout(),
            MultiTimeframe(),
        ]
        strategy_names = [s.name() for s in self.strategies]
        self.ensemble = EnsembleEngine(config, strategy_names)

        # Tracking
        self.tick = 0
        self.prices: Dict[str, float] = {}
        self.trades: List[Dict] = []
        self.equity_curve: List[Dict] = []
        self.signals_log: List[Dict] = []

    def run(self) -> Dict:
        """Run the backtest and return results."""
        symbols = [s.pair for s in self.config.symbols]
        signal_tf = self.config.signal_tf
        context_tf = self.config.context_tf

        print(f"\n{C_CYAN}{C_BOLD}  SWARM v2 — Backtest{C_RESET}")
        print(f"{C_CYAN}  {'='*55}{C_RESET}")
        print(f"  Period:     {self.days} days")
        print(f"  Capital:    ${self.config.capital:,.0f}")
        print(f"  Symbols:    {', '.join(symbols)}")
        print(f"  Timeframes: {signal_tf} (signal) + {context_tf} (context)")
        print(f"  Fees:       {self.config.effective_taker_fee*100:.3f}% per side")
        print()

        # ── Load historical data ──
        print(f"  Loading historical data...")

        # We need extra warmup days so indicators are ready at backtest start
        warmup_days = 14  # enough for 1h context indicators
        total_days = self.days + warmup_days

        all_candles: Dict[str, Dict[str, List[Candle]]] = {}
        for sym in symbols:
            all_candles[sym] = {}
            self.store.init_symbol(sym, [signal_tf, context_tf])

            for tf, d in [(signal_tf, total_days), (context_tf, total_days)]:
                candles = self.feed.fetch_historical(sym, tf, d)
                all_candles[sym][tf] = candles
                print(f"    {sym} {tf}: {len(candles)} candles")
                time.sleep(0.3)

        # ── Determine backtest window ──
        # Use signal-timeframe candles to define the window
        # First N candles are warmup, rest is backtest
        ref_sym = symbols[0]
        ref_candles = all_candles[ref_sym][signal_tf]
        if not ref_candles:
            print(f"{C_RED}  No data loaded. Aborting.{C_RESET}")
            return {}

        # Find the timestamp that marks the start of the actual backtest
        # (after warmup period)
        tf_ms = {"1m": 60000, "5m": 300000, "15m": 900000, "1h": 3600000}
        warmup_candles = warmup_days * 86400000 // tf_ms.get(signal_tf, 300000)
        backtest_start_idx = min(warmup_candles, len(ref_candles) - 100)
        backtest_start_ts = ref_candles[backtest_start_idx].timestamp

        # ── Feed warmup candles into store ──
        print(f"\n  Warming up indicators ({warmup_candles} candles)...")
        for sym in symbols:
            for tf in [signal_tf, context_tf]:
                warmup = [c for c in all_candles[sym][tf]
                          if c.timestamp < backtest_start_ts]
                if warmup:
                    self.store.add_candles(sym, tf, warmup)

        # ── Simulate candle by candle ──
        # Collect all signal-tf candles in the backtest window
        backtest_candles_by_ts: Dict[int, Dict[str, Candle]] = {}
        for sym in symbols:
            for c in all_candles[sym][signal_tf]:
                if c.timestamp >= backtest_start_ts:
                    if c.timestamp not in backtest_candles_by_ts:
                        backtest_candles_by_ts[c.timestamp] = {}
                    backtest_candles_by_ts[c.timestamp][sym] = c

        # Also prepare context candles indexed by timestamp
        context_candles_by_sym: Dict[str, List[Candle]] = {}
        for sym in symbols:
            context_candles_by_sym[sym] = [
                c for c in all_candles[sym][context_tf]
                if c.timestamp >= backtest_start_ts
            ]
            self._context_idx = {sym: 0 for sym in symbols}

        sorted_timestamps = sorted(backtest_candles_by_ts.keys())
        total_ticks = len(sorted_timestamps)

        print(f"  Simulating {total_ticks} ticks...")
        print()

        progress_interval = max(1, total_ticks // 20)
        start_time = time.time()

        for i, ts in enumerate(sorted_timestamps):
            candles_this_tick = backtest_candles_by_ts[ts]

            # Ingest signal candles
            for sym, candle in candles_this_tick.items():
                self.store.add_candle(sym, signal_tf, candle)
                self.prices[sym] = candle.close

            # Ingest any context candles that have closed by this timestamp
            for sym in symbols:
                ctx_list = context_candles_by_sym.get(sym, [])
                idx = self._context_idx[sym]
                while idx < len(ctx_list) and ctx_list[idx].timestamp <= ts:
                    self.store.add_candle(sym, context_tf, ctx_list[idx])
                    idx += 1
                self._context_idx[sym] = idx

            # Run the strategy pipeline (same as live bot)
            self._process_tick(list(candles_this_tick.keys()))

            # Record equity curve
            pv = self.risk.portfolio_value(self.prices)
            self.equity_curve.append({
                "tick": self.tick,
                "timestamp": ts,
                "portfolio_value": round(pv, 2),
                "capital": round(self.risk.capital, 2),
                "exposure_pct": round(self.risk.exposure_pct(self.prices) * 100, 1),
            })

            # Progress bar
            if (i + 1) % progress_interval == 0 or i == total_ticks - 1:
                pct = (i + 1) / total_ticks * 100
                elapsed = time.time() - start_time
                pnl = self.risk.realized_pnl
                pnl_col = C_GREEN if pnl >= 0 else C_RED
                sys.stdout.write(
                    f"\r  [{bar(pct, 30)}] {pct:5.1f}%  "
                    f"tick {self.tick}  "
                    f"trades={len(self.trades)}  "
                    f"P&L={pnl_col}${pnl:+,.2f}{C_RESET}  "
                    f"({elapsed:.0f}s)    "
                )
                sys.stdout.flush()

        print("\n")

        # ── Close all open positions at final prices ──
        for sym in symbols:
            if (sym in self.risk.positions and
                    self.risk.positions[sym].qty > 0 and
                    sym in self.prices):
                self._do_sell(sym, "BACKTEST_END")
                print(f"  Closed open {sym} position at backtest end")

        # ── Build results ──
        return self._build_results(sorted_timestamps)

    def _process_tick(self, symbols: List[str]):
        """Process one tick — mirrors main.py _on_tick logic."""
        self.tick += 1

        all_signals: Dict[str, Dict[str, Optional[Signal]]] = {}

        for symbol in symbols:
            signal_ind = self.store.get_indicators(symbol, self.config.signal_tf)
            context_ind = self.store.get_indicators(symbol, self.config.context_tf)

            if signal_ind is None:
                continue

            price = signal_ind.price
            self.prices[symbol] = price

            signals: Dict[str, Optional[Signal]] = {}
            for strat in self.strategies:
                if self.store.candle_count(symbol, self.config.signal_tf) < strat.required_candles():
                    signals[strat.name()] = None
                    continue
                try:
                    sig = strat.generate_signal(symbol, signal_ind, context_ind)
                    signals[strat.name()] = sig
                except Exception:
                    signals[strat.name()] = None

            all_signals[symbol] = signals

            for name, sig in signals.items():
                action = sig.action if sig else None
                self.ensemble.record_signal(name, action)
                ret = (price - signal_ind.prev_price) / signal_ind.prev_price if signal_ind.prev_price > 0 else 0
                if action == Action.BUY:
                    self.ensemble.record_return(name, ret, had_signal=True)
                elif action == Action.SELL:
                    self.ensemble.record_return(name, -ret, had_signal=True)

        self.ensemble.update_weights()

        # Check exits
        exits = self.risk.check_exits(self.prices)
        for exit_sym, exit_reason in exits:
            self._do_sell(exit_sym, exit_reason)

        self.risk.check_drawdown()

        # Evaluate ensemble
        for symbol, signals in all_signals.items():
            result = self.ensemble.evaluate(signals)
            if result:
                action, score, details = result
                if action == Action.BUY:
                    self._do_buy(symbol, score, details)
                elif action == Action.SELL:
                    self._do_sell(symbol, "ENSEMBLE", score, details)

    def _do_buy(self, symbol: str, score: float, details: Dict):
        sym_cfg = self.config.get_symbol(symbol)
        if sym_cfg is None:
            return

        entry_usd = self.risk.entry_size_usd()
        allowed, reason = self.risk.can_open(symbol, entry_usd)
        if not allowed:
            return

        price = self.prices.get(symbol, 0)
        if price <= 0:
            return

        calc = self.fee_model.calculate_buy(entry_usd, price, sym_cfg)
        qty = calc["qty"]
        fee = calc["fee_usd"]

        if qty <= sym_cfg.min_qty:
            return

        voters = [k for k, v in details.items() if v.get("action") == "BUY"]
        self.risk.open_position(symbol, qty, calc["exec_price"], fee, ",".join(voters))

        trade = {
            "tick": self.tick,
            "action": "BUY",
            "symbol": symbol,
            "price": round(price, 2),
            "exec_price": round(calc["exec_price"], 2),
            "qty": qty,
            "value_usd": round(entry_usd, 2),
            "fee_usd": round(fee, 2),
            "ensemble_score": round(score, 3),
            "voters": voters,
            "exposure_after": round(self.risk.exposure_pct(self.prices) * 100, 1),
        }
        self.trades.append(trade)

    def _do_sell(self, symbol: str, reason: str = "ENSEMBLE",
                 score: float = 0, details: Dict = None):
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

        calc = self.fee_model.calculate_sell(pos.qty, price, sym_cfg)
        fee = calc["fee_usd"]
        net = calc["net_value"]

        result = self.risk.close_position(symbol, net, fee, calc["exec_price"])

        trade = {
            "tick": self.tick,
            "action": reason,
            "symbol": symbol,
            "price": round(price, 2),
            "exec_price": round(calc["exec_price"], 2),
            "qty": pos.qty,
            "net_value": round(net, 2),
            "fee_usd": round(fee, 2),
            "pnl_usd": result.get("pnl_usd", 0),
            "pnl_pct": result.get("pnl_pct", 0),
            "entry_price": result.get("entry", 0),
            "ensemble_score": round(score, 3),
        }
        self.trades.append(trade)

    def _build_results(self, timestamps: list) -> Dict:
        """Build the final results dict."""
        status = self.risk.get_status(self.prices)

        # Trade analysis
        sells = [t for t in self.trades if t["action"] != "BUY"]
        wins = [t for t in sells if t.get("pnl_usd", 0) > 0]
        losses = [t for t in sells if t.get("pnl_usd", 0) <= 0]

        exit_reasons = {}
        for t in sells:
            r = t["action"]
            if r not in exit_reasons:
                exit_reasons[r] = {"count": 0, "pnl": 0}
            exit_reasons[r]["count"] += 1
            exit_reasons[r]["pnl"] += t.get("pnl_usd", 0)

        # Strategy contribution
        buy_trades = [t for t in self.trades if t["action"] == "BUY"]
        strategy_votes = {}
        for t in buy_trades:
            for v in t.get("voters", []):
                if v not in strategy_votes:
                    strategy_votes[v] = 0
                strategy_votes[v] += 1

        # Equity curve stats
        if self.equity_curve:
            peak = max(e["portfolio_value"] for e in self.equity_curve)
            max_dd = 0
            running_peak = self.config.capital
            for e in self.equity_curve:
                pv = e["portfolio_value"]
                if pv > running_peak:
                    running_peak = pv
                dd = (running_peak - pv) / running_peak
                max_dd = max(max_dd, dd)
        else:
            peak = self.config.capital
            max_dd = 0

        # Avg win / avg loss
        avg_win = sum(t["pnl_usd"] for t in wins) / len(wins) if wins else 0
        avg_loss = sum(t["pnl_usd"] for t in losses) / len(losses) if losses else 0
        profit_factor = (sum(t["pnl_usd"] for t in wins) /
                        abs(sum(t["pnl_usd"] for t in losses))) if losses and sum(t["pnl_usd"] for t in losses) != 0 else float('inf')

        # Time in market
        ticks_in_position = sum(1 for e in self.equity_curve if e["exposure_pct"] > 0)
        time_in_market = ticks_in_position / len(self.equity_curve) * 100 if self.equity_curve else 0

        # Date range
        if timestamps:
            start_dt = datetime.fromtimestamp(timestamps[0] / 1000, tz=timezone.utc)
            end_dt = datetime.fromtimestamp(timestamps[-1] / 1000, tz=timezone.utc)
        else:
            start_dt = end_dt = datetime.now(timezone.utc)

        results = {
            "backtest": {
                "period_days": self.days,
                "start": start_dt.strftime("%Y-%m-%d %H:%M"),
                "end": end_dt.strftime("%Y-%m-%d %H:%M"),
                "ticks": self.tick,
                "start_capital": self.config.capital,
            },
            "performance": {
                "end_capital": status["portfolio_value"],
                "total_return_pct": status["total_return_pct"],
                "realized_pnl": status["realized_pnl"],
                "total_fees": status["total_fees"],
                "net_pnl_after_fees": round(status["realized_pnl"], 2),
                "max_drawdown_pct": round(max_dd * 100, 2),
                "peak_value": round(peak, 2),
            },
            "trades": {
                "total_round_trips": len(sells),
                "wins": len(wins),
                "losses": len(losses),
                "win_rate_pct": round(len(wins) / len(sells) * 100, 1) if sells else 0,
                "avg_win_usd": round(avg_win, 2),
                "avg_loss_usd": round(avg_loss, 2),
                "profit_factor": round(profit_factor, 2) if profit_factor != float('inf') else "inf",
                "largest_win": round(max((t["pnl_usd"] for t in sells), default=0), 2),
                "largest_loss": round(min((t.get("pnl_usd", 0) for t in sells), default=0), 2),
                "time_in_market_pct": round(time_in_market, 1),
            },
            "exit_reasons": {k: {"count": v["count"], "total_pnl": round(v["pnl"], 2)}
                            for k, v in exit_reasons.items()},
            "strategy_votes": strategy_votes,
            "ensemble": {
                "ranking": self.ensemble.get_ranking(),
            },
            "config": {
                "fee_rate": self.config.effective_taker_fee,
                "stop_loss": self.config.stop_loss,
                "take_profit": self.config.take_profit,
                "trailing_activate": self.config.trailing_stop_activate,
                "trailing_distance": self.config.trailing_stop_distance,
                "max_exposure": self.config.max_exposure,
                "entry_size": self.config.entry_size,
                "consensus_threshold": self.config.consensus_threshold,
            },
            "all_trades": self.trades,
            "equity_curve": self.equity_curve[::max(1, len(self.equity_curve) // 200)],
        }

        return results


def print_results(results: Dict):
    """Pretty-print backtest results to console."""
    bt = results["backtest"]
    perf = results["performance"]
    tr = results["trades"]
    exits = results.get("exit_reasons", {})
    votes = results.get("strategy_votes", {})
    ranking = results.get("ensemble", {}).get("ranking", [])

    ret_col = C_GREEN if perf["total_return_pct"] >= 0 else C_RED
    pnl_col = C_GREEN if perf["realized_pnl"] >= 0 else C_RED

    print(f"{C_CYAN}{'='*60}{C_RESET}")
    print(f"{C_CYAN}  BACKTEST RESULTS{C_RESET}")
    print(f"{C_CYAN}{'='*60}{C_RESET}")

    print(f"\n  {C_BOLD}Period{C_RESET}")
    print(f"  {bt['start']}  \u2192  {bt['end']}  ({bt['period_days']} days, {bt['ticks']} ticks)")

    print(f"\n  {C_BOLD}Performance{C_RESET}")
    print(f"  Start capital:    ${bt['start_capital']:>10,.2f}")
    print(f"  End capital:      {ret_col}${perf['end_capital']:>10,.2f}{C_RESET}")
    print(f"  Total return:     {ret_col}{perf['total_return_pct']:>+10.2f}%{C_RESET}")
    print(f"  Realized P&L:     {pnl_col}${perf['realized_pnl']:>+10,.2f}{C_RESET}")
    print(f"  Total fees:       ${perf['total_fees']:>10,.2f}")
    print(f"  Net after fees:   {pnl_col}${perf['net_pnl_after_fees']:>+10,.2f}{C_RESET}")
    print(f"  Max drawdown:     {perf['max_drawdown_pct']:>10.2f}%")
    print(f"  Peak value:       ${perf['peak_value']:>10,.2f}")

    print(f"\n  {C_BOLD}Trades{C_RESET}")
    print(f"  Round trips:      {tr['total_round_trips']:>10}")
    print(f"  Wins / Losses:    {C_GREEN}{tr['wins']}{C_RESET} / {C_RED}{tr['losses']}{C_RESET}")
    wr_col = C_GREEN if tr["win_rate_pct"] >= 50 else C_YELLOW
    print(f"  Win rate:         {wr_col}{tr['win_rate_pct']:>10.1f}%{C_RESET}")
    print(f"  Avg win:          {C_GREEN}${tr['avg_win_usd']:>+10,.2f}{C_RESET}")
    print(f"  Avg loss:         {C_RED}${tr['avg_loss_usd']:>+10,.2f}{C_RESET}")
    pf = tr['profit_factor']
    pf_str = f"{pf:.2f}" if isinstance(pf, float) else pf
    print(f"  Profit factor:    {pf_str:>10}")
    print(f"  Largest win:      {C_GREEN}${tr['largest_win']:>+10,.2f}{C_RESET}")
    print(f"  Largest loss:     {C_RED}${tr['largest_loss']:>+10,.2f}{C_RESET}")
    print(f"  Time in market:   {tr['time_in_market_pct']:>10.1f}%")

    if exits:
        print(f"\n  {C_BOLD}Exit reasons{C_RESET}")
        for reason, data in sorted(exits.items(), key=lambda x: -x[1]["count"]):
            pnl_c = C_GREEN if data["total_pnl"] >= 0 else C_RED
            print(f"    {reason:<18} {data['count']:>3} trades  "
                  f"{pnl_c}${data['total_pnl']:>+10,.2f}{C_RESET}")

    if votes:
        print(f"\n  {C_BOLD}Strategy contributions (BUY votes){C_RESET}")
        for strat, count in sorted(votes.items(), key=lambda x: -x[1]):
            print(f"    {strat:<18} {count:>3} votes")

    if ranking:
        print(f"\n  {C_BOLD}Final strategy ranking{C_RESET}")
        for i, r in enumerate(ranking):
            w_pct = r["weight"] * 100
            print(f"    #{i+1}  {r['strategy']:<14} "
                  f"Sharpe {r['sharpe']:>6.2f}  "
                  f"w={r['weight']:.3f}  [{bar(w_pct)}]")

    print(f"\n{C_CYAN}{'='*60}{C_RESET}\n")


def main():
    parser = argparse.ArgumentParser(description="SWARM v2 — Backtest")
    parser.add_argument("--config", type=str, default="config.yaml")
    parser.add_argument("--days", type=int, default=30,
                        help="Days to backtest (default: 30)")
    parser.add_argument("--capital", type=float, default=None,
                        help="Starting capital (overrides config)")
    parser.add_argument("--output", type=str, default="backtest_results.json",
                        help="Output JSON file (default: backtest_results.json)")
    args = parser.parse_args()

    overrides = {}
    if args.capital:
        overrides["capital"] = args.capital

    config_path = args.config
    if not os.path.exists(config_path):
        script_dir = os.path.dirname(os.path.abspath(__file__))
        config_path = os.path.join(script_dir, "config.yaml")

    logging.basicConfig(level=logging.WARNING, format="%(message)s")

    config = load_config(config_path, overrides)

    bt = Backtester(config, args.days)
    results = bt.run()

    if not results:
        print(f"{C_RED}  Backtest failed — no results.{C_RESET}")
        return

    # Console output
    print_results(results)

    # JSON output
    try:
        with open(args.output, "w") as f:
            json.dump(results, f, indent=2, default=str)
        print(f"  Results saved to: {args.output}\n")
    except Exception as e:
        print(f"  Could not save JSON: {e}")


if __name__ == "__main__":
    main()
