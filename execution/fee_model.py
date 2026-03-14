"""
Fee model — exact Binance fee calculation, single-pass, no double counting.
"""

from core import Config, SymbolConfig


class FeeModel:

    def __init__(self, config: Config):
        self.config = config

    def effective_fee_rate(self) -> float:
        """Get the effective taker fee rate (with optional BNB discount)."""
        return self.config.effective_taker_fee

    def calculate_buy(self, order_value_usd: float, price: float,
                      symbol_cfg: SymbolConfig) -> dict:
        """
        Calculate exact quantities for a buy order.

        Returns dict with: qty, fee_usd, effective_cost, net_qty
        The fee is deducted from the order value ONCE.
        Slippage adjusts the execution price separately.
        """
        fee_rate = self.effective_fee_rate()
        slippage_factor = 1 + symbol_cfg.slippage_bps / 10_000

        # Execution price includes slippage
        exec_price = price * slippage_factor

        # Fee is on the order value
        fee_usd = order_value_usd * fee_rate

        # What we actually get after fee
        net_value = order_value_usd - fee_usd
        qty = net_value / exec_price

        # Round to symbol precision
        qty = self._floor_qty(qty, symbol_cfg.qty_precision)

        return {
            "qty": qty,
            "exec_price": exec_price,
            "fee_usd": fee_usd,
            "fee_rate": fee_rate,
            "total_cost": order_value_usd,
            "slippage_bps": symbol_cfg.slippage_bps,
        }

    def calculate_sell(self, qty: float, price: float,
                       symbol_cfg: SymbolConfig) -> dict:
        """
        Calculate exact proceeds for a sell order.

        Returns dict with: gross_value, fee_usd, net_value
        """
        fee_rate = self.effective_fee_rate()
        slippage_factor = 1 - symbol_cfg.slippage_bps / 10_000

        exec_price = price * slippage_factor
        gross_value = qty * exec_price
        fee_usd = gross_value * fee_rate
        net_value = gross_value - fee_usd

        return {
            "gross_value": gross_value,
            "exec_price": exec_price,
            "fee_usd": fee_usd,
            "fee_rate": fee_rate,
            "net_value": net_value,
            "slippage_bps": symbol_cfg.slippage_bps,
        }

    def breakeven_check(self, entry_price: float, current_price: float,
                        symbol_cfg: SymbolConfig) -> bool:
        """
        Would a round-trip trade (buy at entry, sell now) be profitable after costs?
        Used to filter trades that can't overcome the fee + slippage.
        """
        fee_rate = self.effective_fee_rate()
        slip = symbol_cfg.slippage_bps / 10_000
        # Total round-trip cost: 2x fee + 2x slippage
        total_cost_pct = 2 * fee_rate + 2 * slip
        price_change = (current_price - entry_price) / entry_price
        return price_change > total_cost_pct

    @staticmethod
    def _floor_qty(qty: float, precision: int) -> float:
        factor = 10 ** precision
        return int(qty * factor) / factor
