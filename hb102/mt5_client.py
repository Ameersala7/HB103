from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import os
from pathlib import Path
from typing import Any

import pandas as pd

try:
    import MetaTrader5 as mt5
except ImportError:  # pragma: no cover
    mt5 = None


TIMEFRAME_MAP = {
    "M1": None if mt5 is None else mt5.TIMEFRAME_M1,
    "M5": None if mt5 is None else mt5.TIMEFRAME_M5,
    "M15": None if mt5 is None else mt5.TIMEFRAME_M15,
    "M30": None if mt5 is None else mt5.TIMEFRAME_M30,
    "H1": None if mt5 is None else mt5.TIMEFRAME_H1,
    "H4": None if mt5 is None else mt5.TIMEFRAME_H4,
    "D1": None if mt5 is None else mt5.TIMEFRAME_D1,
}


def _namedtuple_to_dict(value: Any) -> Any:
    if value is None:
        return None
    if hasattr(value, "_asdict"):
        return {key: _namedtuple_to_dict(item) for key, item in value._asdict().items()}
    if isinstance(value, tuple):
        return [_namedtuple_to_dict(item) for item in value]
    return value


def normalize_rates_frame(frame: pd.DataFrame) -> pd.DataFrame:
    if frame is None or frame.empty:
        return pd.DataFrame(columns=["open_time", "open", "high", "low", "close", "tick_volume", "real_volume", "spread"])

    output = frame.copy()
    output = output.rename(columns={"time": "open_time"})
    output["open_time"] = pd.to_datetime(output["open_time"], unit="s", utc=True, errors="coerce").dt.tz_localize(None)
    for column in ["open", "high", "low", "close", "tick_volume", "real_volume", "spread"]:
        if column not in output.columns:
            output[column] = 0
        output[column] = pd.to_numeric(output[column], errors="coerce")
    output = output.dropna(subset=["open_time", "open", "high", "low", "close"]).drop_duplicates(subset=["open_time"])
    return output.sort_values("open_time").reset_index(drop=True)


@dataclass
class MT5Credentials:
    terminal_path: str = ""
    login: str = ""
    password: str = ""
    server: str = ""
    portable: bool = False


def portable_mode_disabled_reason(terminal_path: str) -> str:
    path_text = os.path.expandvars(str(terminal_path or "").strip().strip('"'))
    if not path_text:
        return ""

    try:
        terminal_dir = Path(path_text).expanduser().resolve().parent
    except OSError:
        terminal_dir = Path(path_text).expanduser().parent

    for root in _program_files_roots():
        if _is_relative_to(terminal_dir, root):
            return (
                "Portable mode is disabled for MT5 terminals installed under Program Files "
                "because Edge WebView cannot write its data there."
            )
    return ""


def effective_portable_mode(terminal_path: str, portable: bool) -> tuple[bool, str]:
    if not portable:
        return False, ""
    reason = portable_mode_disabled_reason(terminal_path)
    if reason:
        return False, reason
    return True, ""


def _program_files_roots() -> list[Path]:
    roots: list[Path] = []
    for name in ("ProgramFiles", "ProgramFiles(x86)", "ProgramW6432"):
        raw = os.getenv(name, "").strip()
        if not raw:
            continue
        try:
            root = Path(raw).expanduser().resolve()
        except OSError:
            root = Path(raw).expanduser()
        if root not in roots:
            roots.append(root)
    return roots


def _is_relative_to(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


class MT5Client:
    def __init__(self) -> None:
        self._connected = False
        self._last_connection: dict[str, Any] = {"ok": False, "message": "Disconnected"}

    @property
    def available(self) -> bool:
        return mt5 is not None

    def connect(self, credentials: MT5Credentials) -> dict[str, Any]:
        if mt5 is None:
            self._last_connection = {"ok": False, "message": "Python package `MetaTrader5` is not installed."}
            return dict(self._last_connection)
        if self._connected:
            return dict(self._last_connection)

        path_text = credentials.terminal_path.strip().strip('"')
        portable, portable_note = effective_portable_mode(path_text, bool(credentials.portable))
        kwargs: dict[str, Any] = {"portable": portable}
        if path_text:
            kwargs["path"] = path_text
        if credentials.login.strip() and credentials.password and credentials.server.strip():
            kwargs["login"] = int(credentials.login.strip())
            kwargs["password"] = credentials.password
            kwargs["server"] = credentials.server.strip()

        ok = mt5.initialize(**kwargs)
        if not ok:
            self._last_connection = {"ok": False, "message": self._last_error_message()}
            return dict(self._last_connection)

        self._connected = True
        message = "Connected"
        if portable_note:
            message = f"{message}. {portable_note}"
        self._last_connection = {
            "ok": True,
            "message": message,
            "terminal_info": _namedtuple_to_dict(mt5.terminal_info()),
            "account_info": _namedtuple_to_dict(mt5.account_info()),
        }
        return dict(self._last_connection)

    def shutdown(self) -> None:
        if mt5 is not None and self._connected:
            mt5.shutdown()
        self._connected = False

    def list_symbols(self, search_text: str = "") -> list[str]:
        if mt5 is None:
            return []
        text = search_text.strip().lower()
        symbols = mt5.symbols_get()
        names = sorted({str(item.name) for item in symbols or []})
        if not text:
            return names
        return [name for name in names if text in name.lower()]

    def symbol_info(self, symbol: str) -> dict[str, Any] | None:
        if mt5 is None:
            return None
        info = mt5.symbol_info(symbol)
        if info is None:
            return None
        if not getattr(info, "visible", True):
            mt5.symbol_select(symbol, True)
            info = mt5.symbol_info(symbol)
        return _namedtuple_to_dict(info)

    def get_tick(self, symbol: str) -> dict[str, Any] | None:
        if mt5 is None:
            return None
        tick = mt5.symbol_info_tick(symbol)
        data = _namedtuple_to_dict(tick)
        if data and "time" in data:
            data["tick_time"] = pd.to_datetime(data["time"], unit="s", utc=True).tz_localize(None)
        return data

    def get_rates(self, symbol: str, timeframe: str, bars: int) -> pd.DataFrame:
        if mt5 is None:
            return pd.DataFrame()
        rates = mt5.copy_rates_from_pos(symbol, self._timeframe_value(timeframe), 0, int(bars))
        return normalize_rates_frame(pd.DataFrame(rates)) if rates is not None else pd.DataFrame()

    def get_rates_range(self, symbol: str, timeframe: str, date_from: datetime, date_to: datetime | None = None) -> pd.DataFrame:
        if mt5 is None:
            return pd.DataFrame()
        safe_from = self._as_utc(date_from)
        safe_to = self._as_utc(date_to or datetime.now(timezone.utc))
        rates = mt5.copy_rates_range(symbol, self._timeframe_value(timeframe), safe_from, safe_to)
        return normalize_rates_frame(pd.DataFrame(rates)) if rates is not None else pd.DataFrame()

    def download_full_history(self, symbol: str, timeframe: str, chunk_size: int = 50_000) -> pd.DataFrame:
        if mt5 is None:
            return pd.DataFrame()
        frames: list[pd.DataFrame] = []
        start = 0
        while True:
            rates = mt5.copy_rates_from_pos(symbol, self._timeframe_value(timeframe), start, int(chunk_size))
            if rates is None or len(rates) == 0:
                break
            frames.append(pd.DataFrame(rates))
            if len(rates) < chunk_size:
                break
            start += len(rates)
        if not frames:
            return pd.DataFrame()
        merged = pd.concat(reversed(frames), ignore_index=True)
        return normalize_rates_frame(merged)

    def get_positions(self, symbol: str | None = None, magic: int | None = None) -> list[dict[str, Any]]:
        if mt5 is None:
            return []
        positions = mt5.positions_get(symbol=symbol) if symbol else mt5.positions_get()
        rows = [_namedtuple_to_dict(item) for item in positions or []]
        if magic is not None:
            rows = [row for row in rows if int(row.get("magic", 0)) == int(magic)]
        return rows

    def send_market_order(
        self,
        symbol: str,
        side: str,
        deviation: int,
        magic: int,
        comment: str,
        tp: float | None = None,
        target_profit: float = 0.0,
        backup_sizing: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if mt5 is None:
            return {"ok": False, "message": "Python package `MetaTrader5` is not installed."}
        tick = mt5.symbol_info_tick(symbol)
        info = mt5.symbol_info(symbol)
        if tick is None or info is None:
            return {"ok": False, "message": f"Symbol `{symbol}` is not available in MT5."}
        is_buy = side.strip().upper() == "BUY"
        open_price = self._normalize_price(float(tick.ask if is_buy else tick.bid), info)
        if float(target_profit or 0.0) <= 0.0:
            return {"ok": False, "stage": "target_profit_sizing", "message": "Target Profit must be greater than 0."}
        if tp is None:
            return {"ok": False, "stage": "target_profit_sizing", "message": "Target profit sizing requires a take-profit price."}
        sizing_result = self._calculate_target_profit_volume(
            symbol=symbol,
            side=side,
            target_profit=float(target_profit),
            open_price=open_price,
            close_price=float(tp),
            symbol_info=info,
        )
        if not sizing_result.get("ok"):
            backup_result = self._backup_target_profit_volume(
                side=side,
                target_profit=float(target_profit),
                symbol_info=info,
                backup_sizing=backup_sizing,
            )
            if not backup_result.get("ok"):
                return sizing_result
            sizing_result = backup_result
        order_volume = float(sizing_result["volume"])
        request = {
            "action": mt5.TRADE_ACTION_DEAL,
            "symbol": symbol,
            "volume": self._normalize_volume(order_volume, info),
            "type": mt5.ORDER_TYPE_BUY if is_buy else mt5.ORDER_TYPE_SELL,
            "price": open_price,
            "deviation": int(deviation),
            "magic": int(magic),
            "comment": comment[:31],
            "type_time": mt5.ORDER_TIME_GTC,
        }
        if tp is not None:
            request["tp"] = self._normalize_price(float(tp), info)

        request, check_result = self._prepare_checked_request(request, info)
        if not check_result.get("ok"):
            check_result["sizing"] = sizing_result
            return check_result

        result = mt5.order_send(request)
        trade_result = self._trade_result(result, request)
        trade_result["sizing"] = sizing_result
        return trade_result

    def calculate_target_profit_volume(
        self,
        symbol: str,
        side: str,
        target_profit: float,
        open_price: float,
        close_price: float,
    ) -> dict[str, Any]:
        if mt5 is None:
            return {"ok": False, "stage": "target_profit_sizing", "message": "Python package `MetaTrader5` is not installed."}
        info = mt5.symbol_info(symbol)
        if info is None:
            return {"ok": False, "stage": "target_profit_sizing", "message": f"Symbol `{symbol}` is not available in MT5."}
        return self._calculate_target_profit_volume(
            symbol=symbol,
            side=side,
            target_profit=target_profit,
            open_price=open_price,
            close_price=close_price,
            symbol_info=info,
        )

    def modify_position_targets(self, symbol: str, position_ticket: int, tp: float | None) -> dict[str, Any]:
        if mt5 is None:
            return {"ok": False, "message": "Python package `MetaTrader5` is not installed."}
        info = mt5.symbol_info(symbol)
        normalized_tp = 0.0 if tp is None else self._normalize_price(float(tp), info)
        request = {
            "action": mt5.TRADE_ACTION_SLTP,
            "position": int(position_ticket),
            "symbol": symbol,
            "tp": normalized_tp,
            "sl": 0.0,
        }
        result = mt5.order_send(request)
        return self._trade_result(result, request)

    def close_position(
        self,
        symbol: str,
        position_ticket: int,
        volume: float,
        current_side: str,
        deviation: int,
        magic: int,
        comment: str,
    ) -> dict[str, Any]:
        if mt5 is None:
            return {"ok": False, "message": "Python package `MetaTrader5` is not installed."}
        tick = mt5.symbol_info_tick(symbol)
        info = mt5.symbol_info(symbol)
        if tick is None or info is None:
            return {"ok": False, "message": f"Symbol `{symbol}` is not available in MT5."}
        is_buy_position = current_side.strip().upper() == "BUY"
        request = {
            "action": mt5.TRADE_ACTION_DEAL,
            "position": int(position_ticket),
            "symbol": symbol,
            "volume": self._normalize_volume(volume, info),
            "type": mt5.ORDER_TYPE_SELL if is_buy_position else mt5.ORDER_TYPE_BUY,
            "price": self._normalize_price(float(tick.bid if is_buy_position else tick.ask), info),
            "deviation": int(deviation),
            "magic": int(magic),
            "comment": comment[:31],
            "type_time": mt5.ORDER_TIME_GTC,
        }

        request, check_result = self._prepare_checked_request(request, info)
        if not check_result.get("ok"):
            return check_result

        result = mt5.order_send(request)
        return self._trade_result(result, request)

    def current_mt5_time(self, symbols: list[str]) -> pd.Timestamp | None:
        for symbol in symbols:
            tick = self.get_tick(symbol)
            tick_time = None if not tick else tick.get("tick_time")
            if tick_time not in (None, ""):
                parsed = pd.to_datetime(tick_time, errors="coerce")
                if not pd.isna(parsed):
                    return parsed
        return pd.Timestamp.now(tz="UTC").tz_localize(None)

    def _timeframe_value(self, timeframe: str) -> int:
        key = timeframe.strip().upper()
        value = TIMEFRAME_MAP.get(key)
        if value is None:
            raise ValueError(f"Unsupported timeframe: {timeframe}")
        return value

    def _last_error_message(self) -> str:
        if mt5 is None:
            return "Python package `MetaTrader5` is not installed."
        code, message = mt5.last_error()
        return f"{code}: {message}"

    def _prepare_checked_request(self, request: dict[str, Any], symbol_info: Any) -> tuple[dict[str, Any], dict[str, Any]]:
        if mt5 is None:
            return request, {"ok": False, "message": "Python package `MetaTrader5` is not installed.", "request": request}

        last_check: dict[str, Any] | None = None
        candidate_fillings = self._filling_candidates(symbol_info)
        invalid_fill_retcode = int(getattr(mt5, "TRADE_RETCODE_INVALID_FILL", -1))

        for filling in candidate_fillings:
            candidate = dict(request)
            candidate["type_filling"] = filling
            check_result = self._trade_check_result(mt5.order_check(candidate), candidate)
            last_check = check_result
            if check_result.get("ok"):
                return candidate, check_result
            if int(check_result.get("retcode", -1)) != invalid_fill_retcode:
                return candidate, check_result

        fallback = dict(request)
        fallback["type_filling"] = candidate_fillings[-1]
        return fallback, last_check or {"ok": False, "message": "MT5 order check failed.", "request": fallback}

    def _filling_candidates(self, symbol_info: Any) -> list[int]:
        if mt5 is None:
            return [0]
        trade_execution = int(getattr(symbol_info, "trade_exemode", -1) or -1)
        if trade_execution == getattr(mt5, "SYMBOL_TRADE_EXECUTION_MARKET", -999):
            return [mt5.ORDER_FILLING_IOC, mt5.ORDER_FILLING_FOK, mt5.ORDER_FILLING_RETURN]
        return [mt5.ORDER_FILLING_RETURN, mt5.ORDER_FILLING_IOC, mt5.ORDER_FILLING_FOK]

    def _normalize_price(self, price: float, symbol_info: Any) -> float:
        digits = int(getattr(symbol_info, "digits", 0) or 0) if symbol_info is not None else 0
        return round(float(price), max(digits, 0))

    def _normalize_volume(self, volume: float, symbol_info: Any) -> float:
        raw_volume = float(volume)
        if symbol_info is None:
            return raw_volume
        min_volume = float(getattr(symbol_info, "volume_min", raw_volume) or raw_volume)
        max_volume = float(getattr(symbol_info, "volume_max", raw_volume) or raw_volume)
        step = float(getattr(symbol_info, "volume_step", 0.0) or 0.0)
        clamped = min(max(raw_volume, min_volume), max_volume)
        if step <= 0:
            return clamped
        units = round((clamped - min_volume) / step)
        normalized = min_volume + units * step
        precision = self._decimal_places(step)
        return round(max(min(normalized, max_volume), min_volume), precision)

    def _calculate_target_profit_volume(
        self,
        symbol: str,
        side: str,
        target_profit: float,
        open_price: float,
        close_price: float,
        symbol_info: Any,
    ) -> dict[str, Any]:
        if mt5 is None:
            return {"ok": False, "stage": "target_profit_sizing", "message": "Python package `MetaTrader5` is not installed."}

        safe_target = abs(float(target_profit or 0.0))
        if safe_target <= 0.0:
            return {"ok": False, "stage": "target_profit_sizing", "message": "Target profit must be greater than 0."}

        normalized_side = side.strip().upper()
        if normalized_side not in {"BUY", "SELL"}:
            return {"ok": False, "stage": "target_profit_sizing", "message": f"Unsupported order side for target profit sizing: {side}."}

        normalized_open = self._normalize_price(open_price, symbol_info)
        normalized_close = self._normalize_price(close_price, symbol_info)
        if normalized_open == normalized_close:
            return {"ok": False, "stage": "target_profit_sizing", "message": "Target profit sizing needs different entry and take-profit prices."}

        reference_volume = self._normalize_volume(1.0, symbol_info)
        if reference_volume <= 0.0:
            return {"ok": False, "stage": "target_profit_sizing", "message": "MT5 returned an invalid reference volume for target profit sizing."}

        order_type = mt5.ORDER_TYPE_BUY if normalized_side == "BUY" else mt5.ORDER_TYPE_SELL
        reference_profit = mt5.order_calc_profit(order_type, symbol, reference_volume, normalized_open, normalized_close)
        sizing_source = "mt5_order_calc_profit"
        if reference_profit is None:
            profit_per_volume = self._tick_value_profit_per_volume(normalized_open, normalized_close, symbol_info)
            if profit_per_volume <= 0.0:
                return {"ok": False, "stage": "target_profit_sizing", "message": f"MT5 could not calculate target profit volume: {self._last_error_message()}"}
            sizing_source = "symbol_tick_value_fallback"
        else:
            reference_profit_abs = abs(float(reference_profit))
            if reference_profit_abs <= 0.0:
                profit_per_volume = self._tick_value_profit_per_volume(normalized_open, normalized_close, symbol_info)
                if profit_per_volume <= 0.0:
                    return {"ok": False, "stage": "target_profit_sizing", "message": "MT5 returned zero profit for the target price move."}
                sizing_source = "symbol_tick_value_fallback"
            else:
                profit_per_volume = reference_profit_abs / reference_volume

        raw_volume = safe_target / profit_per_volume
        normalized_volume = self._normalize_volume(raw_volume, symbol_info)
        expected_profit = profit_per_volume * normalized_volume
        account = mt5.account_info()
        currency = str(getattr(account, "currency", "") or "")

        min_volume = float(getattr(symbol_info, "volume_min", normalized_volume) or normalized_volume)
        max_volume = float(getattr(symbol_info, "volume_max", normalized_volume) or normalized_volume)
        return {
            "ok": True,
            "message": "Target profit volume calculated.",
            "target_profit": safe_target,
            "expected_profit": expected_profit,
            "account_currency": currency,
            "volume": normalized_volume,
            "raw_volume": raw_volume,
            "profit_per_volume": profit_per_volume,
            "volume_min": min_volume,
            "volume_max": max_volume,
            "capped": raw_volume < min_volume or raw_volume > max_volume,
            "open_price": normalized_open,
            "close_price": normalized_close,
            "sizing_source": sizing_source,
        }

    def _tick_value_profit_per_volume(self, open_price: float, close_price: float, symbol_info: Any) -> float:
        if symbol_info is None:
            return 0.0
        tick_size = float(
            getattr(symbol_info, "trade_tick_size", 0.0)
            or getattr(symbol_info, "point", 0.0)
            or 0.0
        )
        tick_value = float(
            getattr(symbol_info, "trade_tick_value_profit", 0.0)
            or getattr(symbol_info, "trade_tick_value", 0.0)
            or getattr(symbol_info, "trade_tick_value_loss", 0.0)
            or 0.0
        )
        if tick_size <= 0.0 or tick_value <= 0.0:
            return 0.0
        ticks = abs(float(close_price) - float(open_price)) / tick_size
        return ticks * tick_value

    def _backup_target_profit_volume(
        self,
        side: str,
        target_profit: float,
        symbol_info: Any,
        backup_sizing: dict[str, Any] | None,
    ) -> dict[str, Any]:
        backup = dict(backup_sizing or {})
        volume = self._safe_float(backup.get("volume"))
        if volume <= 0.0:
            return {"ok": False, "stage": "target_profit_sizing", "message": "No backup sizing volume is available."}

        backup_target = self._safe_float(backup.get("target_profit"))
        safe_target = abs(float(target_profit or 0.0))
        if backup_target > 0.0 and safe_target > 0.0 and abs(backup_target - safe_target) > max(0.01, safe_target * 0.001):
            return {"ok": False, "stage": "target_profit_sizing", "message": "Backup sizing target profit does not match current settings."}

        normalized_volume = self._normalize_volume(volume, symbol_info)
        if normalized_volume <= 0.0:
            return {"ok": False, "stage": "target_profit_sizing", "message": "Backup sizing volume is invalid after broker normalization."}

        profit_per_volume = self._safe_float(backup.get("profit_per_volume"))
        expected_profit = self._safe_float(backup.get("expected_profit"))
        if profit_per_volume > 0.0:
            expected_profit = profit_per_volume * normalized_volume
        elif expected_profit <= 0.0:
            expected_profit = safe_target

        min_volume = float(getattr(symbol_info, "volume_min", normalized_volume) or normalized_volume)
        max_volume = float(getattr(symbol_info, "volume_max", normalized_volume) or normalized_volume)
        return {
            "ok": True,
            "message": "Backup target profit volume used.",
            "target_profit": safe_target,
            "expected_profit": expected_profit,
            "account_currency": str(backup.get("account_currency") or ""),
            "volume": normalized_volume,
            "raw_volume": volume,
            "profit_per_volume": profit_per_volume,
            "volume_min": min_volume,
            "volume_max": max_volume,
            "capped": volume < min_volume or volume > max_volume,
            "open_price": self._safe_float(backup.get("open_price")),
            "close_price": self._safe_float(backup.get("close_price")),
            "sizing_source": "saved_backup",
            "backup_updated_at": str(backup.get("updated_at") or ""),
        }

    def _safe_float(self, value: Any) -> float:
        try:
            return float(value)
        except (TypeError, ValueError):
            return 0.0

    def _decimal_places(self, value: float) -> int:
        text = f"{float(value):.10f}".rstrip("0")
        if "." not in text:
            return 0
        return len(text.split(".", 1)[1])

    def _trade_check_result(self, result: Any, request: dict[str, Any]) -> dict[str, Any]:
        if result is None:
            return {"ok": False, "message": self._last_error_message(), "request": request}
        data = _namedtuple_to_dict(result)
        retcode = int(data.get("retcode", -1))
        data["ok"] = retcode == 0
        data["retcode_name"] = self._retcode_name(retcode)
        data["request"] = request
        data["message"] = self._compose_trade_message(retcode, data.get("comment"))
        return data

    def _trade_result(self, result: Any, request: dict[str, Any]) -> dict[str, Any]:
        if result is None:
            return {"ok": False, "message": self._last_error_message(), "request": request}
        data = _namedtuple_to_dict(result)
        retcode = int(data.get("retcode", 0))
        ok_codes = set()
        if mt5 is not None:
            ok_codes.add(int(mt5.TRADE_RETCODE_DONE))
            ok_codes.add(int(mt5.TRADE_RETCODE_PLACED))
        data["ok"] = retcode in ok_codes
        data["retcode_name"] = self._retcode_name(retcode)
        data["request"] = request
        data["message"] = self._compose_trade_message(retcode, data.get("comment"))
        return data

    def _retcode_name(self, retcode: int) -> str:
        if mt5 is None:
            return ""
        for name in dir(mt5):
            if name.startswith("TRADE_RETCODE_") and int(getattr(mt5, name)) == int(retcode):
                return name
        return ""

    def _compose_trade_message(self, retcode: int, comment: Any) -> str:
        parts = [str(retcode)]
        retcode_name = self._retcode_name(retcode)
        if retcode_name:
            parts.append(retcode_name)
        prefix = " ".join(part for part in parts if part).strip()
        comment_text = str(comment or "").strip()
        if prefix and comment_text:
            return f"{prefix}: {comment_text}"
        if prefix:
            return prefix
        if comment_text:
            return comment_text
        return "MT5 trade result received."

    def _as_utc(self, value: datetime) -> datetime:
        if value.tzinfo is None:
            return value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc)
