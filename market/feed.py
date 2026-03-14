"""
Binance market data feed.
- REST API for historical candle warmup (no API key needed)
- WebSocket for live kline streaming
"""

import json
import time
import threading
import logging
from typing import Dict, List, Optional, Callable

import requests

try:
    import websocket as ws_lib
    HAS_WEBSOCKET = True
except ImportError:
    HAS_WEBSOCKET = False

from core import Candle, Config

log = logging.getLogger("swarm.feed")

BINANCE_PUBLIC_REST = "https://api.binance.com"
BINANCE_PUBLIC_WS = "wss://stream.binance.com:9443/ws"

TF_TO_MS = {
    "1m": 60_000, "3m": 180_000, "5m": 300_000, "15m": 900_000,
    "30m": 1_800_000, "1h": 3_600_000, "4h": 14_400_000, "1d": 86_400_000,
}


class BinanceFeed:
    """Handles both historical data loading and live WebSocket streaming."""

    def __init__(self, config: Config):
        self.config = config
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": "SWARMv2/1.0"})
        self.rest_url = BINANCE_PUBLIC_REST
        self.ws_url = BINANCE_PUBLIC_WS
        self._ws = None
        self._ws_thread = None
        self._running = False
        self._on_candle: Optional[Callable] = None
        self._reconnect_delay = 1

    def fetch_historical(self, symbol: str, timeframe: str, days: int) -> List[Candle]:
        """Fetch historical klines via REST API. No API key needed."""
        tf_ms = TF_TO_MS.get(timeframe, 300_000)
        candles_needed = int(days * 86_400_000 / tf_ms)
        all_candles = []
        end_time = int(time.time() * 1000)

        while len(all_candles) < candles_needed:
            limit = min(1000, candles_needed - len(all_candles))
            try:
                r = self.session.get(
                    f"{self.rest_url}/api/v3/klines",
                    params={
                        "symbol": symbol, "interval": timeframe,
                        "endTime": end_time, "limit": limit,
                    },
                    timeout=15,
                )
                r.raise_for_status()
                data = r.json()
            except Exception as e:
                log.error(f"Failed to fetch klines for {symbol} {timeframe}: {e}")
                break

            if not data:
                break

            for k in data:
                all_candles.append(Candle(
                    timestamp=int(k[0]), open=float(k[1]), high=float(k[2]),
                    low=float(k[3]), close=float(k[4]), volume=float(k[5]),
                    is_closed=True,
                ))

            end_time = int(data[0][0]) - 1
            if len(data) < limit:
                break
            time.sleep(0.2)

        all_candles.sort(key=lambda c: c.timestamp)
        log.info(f"Loaded {len(all_candles)} historical {timeframe} candles for {symbol}")
        return all_candles

    def start_websocket(self, symbols: List[str], timeframes: List[str],
                        on_candle: Callable):
        """Start WebSocket stream for live klines."""
        if not HAS_WEBSOCKET:
            log.error("websocket-client not installed. pip install websocket-client")
            return

        self._on_candle = on_candle
        self._running = True

        streams = []
        for sym in symbols:
            for tf in timeframes:
                streams.append(f"{sym.lower()}@kline_{tf}")

        stream_url = (f"{self.ws_url.replace('/ws', '/stream')}"
                      f"?streams={'/'.join(streams)}")

        def _run():
            while self._running:
                try:
                    log.info("Connecting to WebSocket...")
                    self._ws = ws_lib.WebSocketApp(
                        stream_url,
                        on_message=self._on_ws_message,
                        on_error=self._on_ws_error,
                        on_close=self._on_ws_close,
                        on_open=self._on_ws_open,
                    )
                    self._ws.run_forever(ping_interval=30, ping_timeout=10)
                except Exception as e:
                    log.error(f"WebSocket error: {e}")

                if self._running:
                    log.warning(f"Reconnecting in {self._reconnect_delay}s...")
                    time.sleep(self._reconnect_delay)
                    self._reconnect_delay = min(60, self._reconnect_delay * 2)

        self._ws_thread = threading.Thread(target=_run, daemon=True)
        self._ws_thread.start()

    def stop_websocket(self):
        self._running = False
        if self._ws:
            self._ws.close()

    def _on_ws_open(self, ws):
        log.info("WebSocket connected")
        self._reconnect_delay = 1

    def _on_ws_message(self, ws, message):
        try:
            data = json.loads(message)
            if "data" in data:
                data = data["data"]
            if data.get("e") != "kline":
                return
            k = data["k"]
            candle = Candle(
                timestamp=int(k["t"]), open=float(k["o"]), high=float(k["h"]),
                low=float(k["l"]), close=float(k["c"]), volume=float(k["v"]),
                is_closed=k["x"],
            )
            if self._on_candle:
                self._on_candle(data["s"], k["i"], candle)
        except Exception as e:
            log.error(f"Error parsing WS message: {e}")

    def _on_ws_error(self, ws, error):
        log.error(f"WebSocket error: {error}")

    def _on_ws_close(self, ws, close_status, close_msg):
        log.info(f"WebSocket closed: {close_status} {close_msg}")

    def fetch_price(self, symbol: str) -> Optional[float]:
        """Fetch current price via REST (fallback)."""
        try:
            r = self.session.get(
                f"{self.rest_url}/api/v3/ticker/price",
                params={"symbol": symbol}, timeout=10,
            )
            r.raise_for_status()
            return float(r.json()["price"])
        except Exception:
            return None
