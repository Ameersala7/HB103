from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

import pandas as pd

from .bs_rules import BS_RULE_MODE_ULTIMATE_LOW_VOL, default_bs_rule_mode_for_symbol, normalize_bs_rule_mode
from .constants import (
    DEFAULT_BUY_LOSE,
    DEFAULT_BUY_WIN,
    DEFAULT_DASHBOARD_REFRESH_MODE,
    DEFAULT_DASHBOARD_REFRESH_SECONDS,
    DEFAULT_DASHBOARD_REFRESH_TIMES,
    DEFAULT_HISTORY_LENGTH,
    DEFAULT_TARGET_HEADERS,
    DEFAULT_TARGET_ROWS,
    DEFAULT_TIMEFRAME,
    DEFAULT_WORKER_POLL_SECONDS,
)


@dataclass
class MirrorSettings:
    terminal_path: str = ""
    login: str = ""
    password: str = ""
    server: str = ""
    broker_data_profile: str = ""
    portable: bool = False
    allow_live_trading: bool = False
    auto_execute: bool = False
    comment: str = "HB103"
    worker_poll_seconds: int = DEFAULT_WORKER_POLL_SECONDS
    dashboard_refresh_mode: str = DEFAULT_DASHBOARD_REFRESH_MODE
    dashboard_refresh_seconds: int = DEFAULT_DASHBOARD_REFRESH_SECONDS
    dashboard_refresh_times: str = DEFAULT_DASHBOARD_REFRESH_TIMES

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class SymbolSettings:
    symbol: str
    timeframe: str = DEFAULT_TIMEFRAME
    enabled: bool = True
    target_profit: float = 0.0
    history_length: int = DEFAULT_HISTORY_LENGTH
    default_side: str = "Sell"
    bs_rule_mode: str = BS_RULE_MODE_ULTIMATE_LOW_VOL
    buy_win: float = DEFAULT_BUY_WIN
    buy_lose: float = DEFAULT_BUY_LOSE
    target_rules: list[dict[str, str]] = field(default_factory=lambda: [dict(row) for row in DEFAULT_TARGET_ROWS])

    def target_frame(self) -> pd.DataFrame:
        frame = pd.DataFrame(self.target_rules or [], columns=DEFAULT_TARGET_HEADERS)
        for column in DEFAULT_TARGET_HEADERS:
            if column not in frame.columns:
                frame[column] = ""
        return frame[DEFAULT_TARGET_HEADERS].fillna("").astype(str)

    def data_file(self, root: Path) -> Path:
        safe_name = f"{self.symbol}_{self.timeframe}.parquet".replace("/", "_")
        return root / "data" / "symbols" / safe_name

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, symbol: str, payload: dict[str, Any]) -> "SymbolSettings":
        clean = dict(payload or {})
        clean["symbol"] = symbol
        clean.setdefault("target_rules", [dict(row) for row in DEFAULT_TARGET_ROWS])
        clean.setdefault("bs_rule_mode", default_bs_rule_mode_for_symbol(symbol))
        clean["bs_rule_mode"] = normalize_bs_rule_mode(clean.get("bs_rule_mode"))
        valid = {item.name for item in fields(cls)}
        return cls(**{key: value for key, value in clean.items() if key in valid})


@dataclass
class AppSettings:
    mirror: MirrorSettings = field(default_factory=MirrorSettings)
    selected_symbol: str = ""
    watchlist: list[str] = field(default_factory=list)
    symbols: dict[str, SymbolSettings] = field(default_factory=dict)

    def ensure_symbol(self, symbol: str) -> SymbolSettings:
        normalized = symbol.strip().upper()
        if normalized not in self.symbols:
            self.symbols[normalized] = SymbolSettings(
                symbol=normalized,
                bs_rule_mode=default_bs_rule_mode_for_symbol(normalized),
            )
        if normalized not in self.watchlist:
            self.watchlist.append(normalized)
        if not self.selected_symbol:
            self.selected_symbol = normalized
        return self.symbols[normalized]

    def remove_symbol(self, symbol: str) -> None:
        normalized = symbol.strip().upper()
        self.watchlist = [item for item in self.watchlist if item != normalized]
        self.symbols.pop(normalized, None)
        if self.selected_symbol == normalized:
            self.selected_symbol = self.watchlist[0] if self.watchlist else ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "mirror": self.mirror.to_dict(),
            "selected_symbol": self.selected_symbol,
            "watchlist": list(self.watchlist),
            "symbols": {key: value.to_dict() for key, value in self.symbols.items()},
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "AppSettings":
        raw = dict(payload or {})
        mirror_payload = dict(raw.get("mirror") or {})
        mirror_keys = {item.name for item in fields(MirrorSettings)}
        mirror = MirrorSettings(**{key: value for key, value in mirror_payload.items() if key in mirror_keys})
        watchlist = [str(item).strip().upper() for item in raw.get("watchlist") or [] if str(item).strip()]
        symbols = {
            symbol.strip().upper(): SymbolSettings.from_dict(symbol.strip().upper(), data)
            for symbol, data in dict(raw.get("symbols") or {}).items()
        }
        selected_symbol = str(raw.get("selected_symbol") or "").strip().upper()
        settings = cls(mirror=mirror, selected_symbol=selected_symbol, watchlist=watchlist, symbols=symbols)
        for symbol in watchlist:
            settings.ensure_symbol(symbol)
        if settings.selected_symbol and settings.selected_symbol not in settings.symbols:
            settings.selected_symbol = ""
        if not settings.selected_symbol and settings.watchlist:
            settings.selected_symbol = settings.watchlist[0]
        return settings


@dataclass
class SymbolRuntimeState:
    last_closed_bar_time: str = ""
    last_signal_side: str = ""
    last_signal_bar_open: str = ""
    last_signal_price: float | None = None
    last_executed_row_number: int = 0
    last_executed_row_time: str = ""
    last_executed_side: str = ""
    rows: int = 0
    last_history: str = ""
    last_pattern: str = ""
    last_bs: str = ""
    last_bs_time: str = ""
    profit_lost: float | None = None
    ttl_win: int = 0
    ttl_lose: int = 0
    open_count: int = 0
    max_drop: float | None = None
    max_risk: float | None = None
    recent_rows: list[dict[str, Any]] = field(default_factory=list)
    worker_message: str = ""
    updated_at: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "SymbolRuntimeState":
        clean = dict(payload or {})
        valid = {item.name for item in fields(cls)}
        return cls(**{key: value for key, value in clean.items() if key in valid})


@dataclass
class WorkerState:
    connection_ok: bool = False
    connection_message: str = "Worker not started."
    updated_at: str = ""
    started_at: str = ""
    heartbeat_at: str = ""
    last_cycle_started_at: str = ""
    last_cycle_completed_at: str = ""
    phase: str = "idle"
    active_symbol: str = ""
    pid: int = 0
    last_exception_message: str = ""
    symbols: dict[str, SymbolRuntimeState] = field(default_factory=dict)

    def ensure_symbol(self, symbol: str) -> SymbolRuntimeState:
        normalized = symbol.strip().upper()
        if normalized not in self.symbols:
            self.symbols[normalized] = SymbolRuntimeState()
        return self.symbols[normalized]

    def to_dict(self) -> dict[str, Any]:
        return {
            "connection_ok": self.connection_ok,
            "connection_message": self.connection_message,
            "updated_at": self.updated_at,
            "started_at": self.started_at,
            "heartbeat_at": self.heartbeat_at,
            "last_cycle_started_at": self.last_cycle_started_at,
            "last_cycle_completed_at": self.last_cycle_completed_at,
            "phase": self.phase,
            "active_symbol": self.active_symbol,
            "pid": self.pid,
            "last_exception_message": self.last_exception_message,
            "symbols": {key: value.to_dict() for key, value in self.symbols.items()},
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "WorkerState":
        raw = dict(payload or {})
        symbols = {
            symbol.strip().upper(): SymbolRuntimeState.from_dict(data)
            for symbol, data in dict(raw.get("symbols") or {}).items()
        }
        return cls(
            connection_ok=bool(raw.get("connection_ok", False)),
            connection_message=str(raw.get("connection_message") or "Worker not started."),
            updated_at=str(raw.get("updated_at") or ""),
            started_at=str(raw.get("started_at") or ""),
            heartbeat_at=str(raw.get("heartbeat_at") or ""),
            last_cycle_started_at=str(raw.get("last_cycle_started_at") or ""),
            last_cycle_completed_at=str(raw.get("last_cycle_completed_at") or ""),
            phase=str(raw.get("phase") or "idle"),
            active_symbol=str(raw.get("active_symbol") or ""),
            pid=int(raw.get("pid") or 0),
            last_exception_message=str(raw.get("last_exception_message") or ""),
            symbols=symbols,
        )


@dataclass
class ManagedDeal:
    ticket: int
    symbol: str
    side: str
    row_number: int
    row_time: str
    signal_price: float
    broker_entry_price: float
    tp_price: float
    entered_by_app: bool = True
    opened_at: str = ""
    recovery_triggered: bool = False
    recovery_trigger_time: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "ManagedDeal":
        clean = dict(payload or {})
        valid = {item.name for item in fields(cls)}
        return cls(**{key: value for key, value in clean.items() if key in valid})


@dataclass
class PositionSnapshot:
    symbol: str
    ticket: int
    row_number: int | None
    row_time: str
    side: str
    signal_price: float
    broker_entry_price: float
    volume: float
    profit: float
    tp_on_broker: float
    desired_tp: float
    mode: str
    should_close: bool
    close_reason: str | None
    entered_by_app: bool
    updated_at: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "PositionSnapshot":
        clean = dict(payload or {})
        valid = {item.name for item in fields(cls)}
        return cls(**{key: value for key, value in clean.items() if key in valid})
