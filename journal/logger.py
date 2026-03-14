"""
Trade journal — persistent trade logging and state management.
- trades.json: append-only trade log
- state.json: full system state (overwritten on save)
"""

import json
import time
import logging
from typing import Dict, List, Optional
from pathlib import Path

from core import Config

log = logging.getLogger("swarm.journal")


class Journal:

    def __init__(self, config: Config):
        self.config = config
        self.trade_log_path = Path(config.trade_log)
        self.state_path = Path(config.state_file)
        self.trades: List[Dict] = []
        self._load_existing_trades()

    def _load_existing_trades(self):
        if self.trade_log_path.exists():
            try:
                with open(self.trade_log_path, "r") as f:
                    data = json.load(f)
                if isinstance(data, dict) and "trades" in data:
                    self.trades = data["trades"]
                    log.info(f"Loaded {len(self.trades)} existing trades")
                elif isinstance(data, list):
                    self.trades = data
            except Exception as e:
                log.warning(f"Could not load trade log: {e}")

    def log_trade(self, trade: Dict):
        trade["timestamp"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        trade["trade_number"] = len(self.trades) + 1
        self.trades.append(trade)
        self._save_trades()

    def _save_trades(self):
        summary = {
            "system": "SWARMv2",
            "total_trades": len(self.trades),
            "last_updated": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "trades": self.trades,
        }
        try:
            with open(self.trade_log_path, "w") as f:
                json.dump(summary, f, indent=2, default=str)
        except Exception as e:
            log.error(f"Failed to save trade log: {e}")

    def save_state(self, state: Dict):
        state["saved_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        state["system"] = "SWARMv2"
        try:
            with open(self.state_path, "w") as f:
                json.dump(state, f, indent=2, default=str)
        except Exception as e:
            log.error(f"Failed to save state: {e}")

    def load_state(self) -> Optional[Dict]:
        if not self.state_path.exists():
            return None
        try:
            with open(self.state_path, "r") as f:
                return json.load(f)
        except Exception as e:
            log.warning(f"Could not load state: {e}")
            return None

    def recent_trades(self, n: int = 5) -> List[Dict]:
        return self.trades[-n:]
