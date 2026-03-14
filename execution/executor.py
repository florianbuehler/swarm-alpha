"""
Binance Testnet order executor — places real orders with play money.
"""

import time
import math
import hashlib
import hmac
import logging
from typing import Optional
from urllib.parse import urlencode

import requests

from core import Config, SymbolConfig

log = logging.getLogger("swarm.executor")


class BinanceExecutor:

    def __init__(self, config: Config):
        self.config = config
        self.session = requests.Session()
        self.session.headers.update({"X-MBX-APIKEY": config.api_key})
        self.connected = False
        self.balance_usdt = 0.0
        self.balance_btc = 0.0
        self.balance_eth = 0.0
        self.orders = []

    def _sign(self, params: dict) -> str:
        query = urlencode(params)
        return hmac.new(
            self.config.api_secret.encode(),
            query.encode(),
            hashlib.sha256,
        ).hexdigest()

    def _request(self, method: str, endpoint: str,
                 params: dict = None, signed: bool = False) -> dict:
        params = params or {}
        if signed:
            params["timestamp"] = int(time.time() * 1000)
            params["recvWindow"] = 10000
            params["signature"] = self._sign(params)
        url = f"{self.config.base_url}{endpoint}"
        try:
            if method == "GET":
                r = self.session.get(url, params=params, timeout=10)
            else:
                r = self.session.post(url, params=params, timeout=10)
            r.raise_for_status()
            return r.json()
        except Exception as e:
            log.error(f"API request failed: {e}")
            return {"error": str(e)}

    def connect(self) -> bool:
        """Test connection and fetch balances."""
        if not self.config.api_key or not self.config.api_secret:
            log.warning("No API keys configured — running in simulation mode")
            return False

        result = self._request("GET", "/api/v3/account", signed=True)
        if "error" in result:
            log.error(f"Testnet connection failed: {result['error']}")
            return False

        for bal in result.get("balances", []):
            asset = bal["asset"]
            free = float(bal["free"])
            if asset == "USDT":
                self.balance_usdt = free
            elif asset == "BTC":
                self.balance_btc = free
            elif asset == "ETH":
                self.balance_eth = free

        self.connected = True
        log.info(f"Testnet connected — USDT: ${self.balance_usdt:,.2f} "
                f"BTC: {self.balance_btc:.6f} ETH: {self.balance_eth:.4f}")
        return True

    def refresh_balances(self):
        result = self._request("GET", "/api/v3/account", signed=True)
        if "error" not in result:
            for bal in result.get("balances", []):
                asset = bal["asset"]
                free = float(bal["free"])
                if asset == "USDT":
                    self.balance_usdt = free
                elif asset == "BTC":
                    self.balance_btc = free
                elif asset == "ETH":
                    self.balance_eth = free

    def market_buy(self, symbol: str, usdt_amount: float,
                   sym_cfg: SymbolConfig, reason: str = "") -> dict:
        """Place market buy order on testnet."""
        if not self.connected:
            return {"status": "SIM", "reason": "not connected"}

        # Get current price for quantity calculation
        ticker = self._request("GET", "/api/v3/ticker/price",
                               params={"symbol": symbol})
        if "error" in ticker:
            return {"status": "FAILED", "error": ticker["error"]}

        price = float(ticker["price"])
        qty = usdt_amount / price
        qty = self._floor_qty(qty, sym_cfg.qty_precision)

        if qty <= sym_cfg.min_qty:
            return {"status": "FAILED", "error": "qty below minimum"}

        params = {
            "symbol": symbol,
            "side": "BUY",
            "type": "MARKET",
            "quantity": f"{qty:.{sym_cfg.qty_precision}f}",
        }
        result = self._request("POST", "/api/v3/order", params=params, signed=True)

        if "error" in result:
            return {"status": "FAILED", "error": result["error"]}

        fills = result.get("fills", [])
        fill_price = float(fills[0]["price"]) if fills else price
        fill_qty = float(result.get("executedQty", qty))
        commission = sum(float(f.get("commission", 0)) for f in fills)

        self.refresh_balances()

        order_info = {
            "status": "FILLED", "side": "BUY", "symbol": symbol,
            "price": fill_price, "qty": fill_qty, "commission": commission,
            "orderId": result.get("orderId", ""), "reason": reason,
        }
        self.orders.append(order_info)
        return order_info

    def market_sell(self, symbol: str, qty: float,
                    sym_cfg: SymbolConfig, reason: str = "") -> dict:
        """Place market sell order on testnet."""
        if not self.connected:
            return {"status": "SIM", "reason": "not connected"}

        qty = self._floor_qty(qty, sym_cfg.qty_precision)
        if qty <= sym_cfg.min_qty:
            return {"status": "FAILED", "error": "qty below minimum"}

        params = {
            "symbol": symbol,
            "side": "SELL",
            "type": "MARKET",
            "quantity": f"{qty:.{sym_cfg.qty_precision}f}",
        }
        result = self._request("POST", "/api/v3/order", params=params, signed=True)

        if "error" in result:
            return {"status": "FAILED", "error": result["error"]}

        fills = result.get("fills", [])
        fill_price = float(fills[0]["price"]) if fills else 0
        fill_qty = float(result.get("executedQty", qty))
        commission = sum(float(f.get("commission", 0)) for f in fills)

        self.refresh_balances()

        order_info = {
            "status": "FILLED", "side": "SELL", "symbol": symbol,
            "price": fill_price, "qty": fill_qty, "commission": commission,
            "orderId": result.get("orderId", ""), "reason": reason,
        }
        self.orders.append(order_info)
        return order_info

    def emergency_close_all(self):
        """Close all positions immediately."""
        log.warning("EMERGENCY CLOSE — selling all positions")
        self.refresh_balances()
        results = []
        for sym_cfg in self.config.symbols:
            if sym_cfg.base == "BTC" and self.balance_btc > sym_cfg.min_qty:
                r = self.market_sell(sym_cfg.pair, self.balance_btc, sym_cfg, "EMERGENCY")
                results.append(r)
            elif sym_cfg.base == "ETH" and self.balance_eth > sym_cfg.min_qty:
                r = self.market_sell(sym_cfg.pair, self.balance_eth, sym_cfg, "EMERGENCY")
                results.append(r)
        return results

    def get_status(self) -> dict:
        return {
            "connected": self.connected,
            "usdt": self.balance_usdt,
            "btc": self.balance_btc,
            "eth": self.balance_eth,
            "orders": len(self.orders),
        }

    @staticmethod
    def _floor_qty(qty: float, precision: int) -> float:
        factor = 10 ** precision
        return int(qty * factor) / factor
