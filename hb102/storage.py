from __future__ import annotations

import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
import shutil
import time
from typing import Any
import uuid

import pandas as pd
import pyarrow as pa

from .models import AppSettings, ManagedDeal, PositionSnapshot, WorkerState


class AppStorage:
    SAVE_RETRY_ATTEMPTS = 20
    SAVE_RETRY_DELAY_SECONDS = 0.25
    DEFAULT_BROKER_DATA_PROFILE = "Default data"

    def __init__(self, root: Path) -> None:
        self.root = root
        self.runtime_root = self._resolve_runtime_root(root)
        self.data_dir = self.runtime_root / "data"
        self.output_dir = self.runtime_root / "output"
        self.settings_path = self.output_dir / "settings.json"
        self._active_settings: AppSettings | None = None
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._migrate_legacy_runtime(root)
        self._migrate_legacy_profile_if_needed()

    def set_active_settings(self, settings: AppSettings | None) -> None:
        self._active_settings = settings
        if settings is not None:
            self._ensure_profile_dirs(settings)

    def default_broker_data_profile(self, settings: AppSettings | None = None) -> str:
        settings = settings or self._active_settings or self.load_settings()
        explicit = str(getattr(settings.mirror, "broker_data_profile", "") or "").strip()
        if explicit:
            return explicit
        server = str(getattr(settings.mirror, "server", "") or "").strip()
        if server:
            return f"{server} data"
        return self.DEFAULT_BROKER_DATA_PROFILE

    def normalize_broker_data_profile(self, profile: str) -> str:
        clean = str(profile or "").strip()
        return clean or self.DEFAULT_BROKER_DATA_PROFILE

    def broker_data_slug(self, profile: str) -> str:
        clean = self.normalize_broker_data_profile(profile)
        slug = re.sub(r"[^A-Za-z0-9._-]+", "_", clean).strip("._-")
        return slug or "default_data"

    def list_broker_data_profiles(self, settings: AppSettings | None = None) -> list[str]:
        profiles: dict[str, str] = {}
        active = self.default_broker_data_profile(settings)
        profiles[self.broker_data_slug(active).lower()] = active
        for root in [self.data_dir / "broker_data", self.output_dir / "broker_data"]:
            if not root.exists():
                continue
            for item in root.iterdir():
                if not item.is_dir():
                    continue
                label = self._profile_label_from_dir(item)
                profiles[self.broker_data_slug(label).lower()] = label
        return sorted(profiles.values(), key=str.lower)

    def broker_data_paths(self, settings: AppSettings | None = None) -> dict[str, Path | str]:
        profile = self.default_broker_data_profile(settings)
        return {
            "profile": profile,
            "slug": self.broker_data_slug(profile),
            "data_dir": self._profile_data_dir(settings),
            "output_dir": self._profile_output_dir(settings),
            "symbol_dir": self.symbol_dir_for(settings),
        }

    @property
    def symbol_dir(self) -> Path:
        return self.symbol_dir_for()

    @property
    def worker_state_path(self) -> Path:
        return self._profile_output_dir() / "worker_state.json"

    @property
    def deals_path(self) -> Path:
        return self._profile_output_dir() / "deals_state.json"

    @property
    def positions_path(self) -> Path:
        return self._profile_output_dir() / "positions_state.json"

    @property
    def sizing_path(self) -> Path:
        return self._profile_output_dir() / "sizing_state.json"

    @property
    def events_path(self) -> Path:
        return self._profile_output_dir() / "events.jsonl"

    def symbol_dir_for(self, settings: AppSettings | None = None) -> Path:
        path = self._profile_data_dir(settings) / "symbols"
        path.mkdir(parents=True, exist_ok=True)
        return path

    def _profile_data_dir(self, settings: AppSettings | None = None) -> Path:
        profile = self.default_broker_data_profile(settings)
        path = self.data_dir / "broker_data" / self.broker_data_slug(profile)
        path.mkdir(parents=True, exist_ok=True)
        self._write_profile_meta(path, profile)
        return path

    def _profile_output_dir(self, settings: AppSettings | None = None) -> Path:
        profile = self.default_broker_data_profile(settings)
        path = self.output_dir / "broker_data" / self.broker_data_slug(profile)
        path.mkdir(parents=True, exist_ok=True)
        self._write_profile_meta(path, profile)
        return path

    def _ensure_profile_dirs(self, settings: AppSettings | None = None) -> None:
        self.symbol_dir_for(settings)
        self._profile_output_dir(settings)

    def _profile_label_from_dir(self, path: Path) -> str:
        meta_path = path / "profile.json"
        if meta_path.exists():
            try:
                payload = json.loads(meta_path.read_text(encoding="utf-8"))
                label = str(payload.get("name") or "").strip()
                if label:
                    return label
            except json.JSONDecodeError:
                pass
        return path.name.replace("_", " ")

    def _write_profile_meta(self, path: Path, profile: str) -> None:
        meta_path = path / "profile.json"
        if meta_path.exists():
            return
        try:
            meta_path.write_text(
                json.dumps({"name": self.normalize_broker_data_profile(profile), "slug": path.name}, indent=2),
                encoding="utf-8",
            )
        except OSError:
            pass

    def _resolve_runtime_root(self, root: Path) -> Path:
        app_name = (root.name or "HB103").strip() or "HB103"
        explicit = os.getenv(f"{app_name.upper()}_RUNTIME_DIR", "").strip()
        if explicit:
            return Path(explicit).expanduser().resolve()
        local_appdata = os.getenv("LOCALAPPDATA", "").strip()
        if local_appdata:
            return (Path(local_appdata) / app_name).resolve()
        return root.resolve()

    def _migrate_legacy_runtime(self, root: Path) -> None:
        legacy_data_dir = root / "data"
        legacy_output_dir = root / "output"
        if self.runtime_root.resolve() == root.resolve():
            return

        if legacy_output_dir.exists():
            for source_path in legacy_output_dir.iterdir():
                target_path = self.output_dir / source_path.name
                if target_path.exists():
                    continue
                if source_path.is_file():
                    shutil.copy2(source_path, target_path)

        legacy_symbol_dir = legacy_data_dir / "symbols"
        if legacy_symbol_dir.exists():
            for source_path in legacy_symbol_dir.iterdir():
                target_path = self.data_dir / "symbols" / source_path.name
                if target_path.exists():
                    continue
                target_path.parent.mkdir(parents=True, exist_ok=True)
                if source_path.is_file():
                    shutil.copy2(source_path, target_path)

    def _migrate_legacy_profile_if_needed(self) -> None:
        profile_root = self.data_dir / "broker_data"
        if profile_root.exists() and any(item.is_dir() for item in profile_root.iterdir()):
            return

        settings = self.load_settings()
        self.set_active_settings(settings)

        legacy_symbol_dir = self.data_dir / "symbols"
        if legacy_symbol_dir.exists():
            target_symbol_dir = self.symbol_dir_for(settings)
            for source_path in legacy_symbol_dir.iterdir():
                target_path = target_symbol_dir / source_path.name
                if target_path.exists():
                    continue
                if source_path.is_file():
                    shutil.copy2(source_path, target_path)

        profile_output_dir = self._profile_output_dir(settings)
        for file_name in ["worker_state.json", "deals_state.json", "positions_state.json", "sizing_state.json", "events.jsonl"]:
            source_path = self.output_dir / file_name
            target_path = profile_output_dir / file_name
            if source_path.exists() and source_path.is_file() and not target_path.exists():
                shutil.copy2(source_path, target_path)

    def load_settings(self) -> AppSettings:
        if not self.settings_path.exists():
            return AppSettings()
        try:
            payload = json.loads(self.settings_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return AppSettings()
        return AppSettings.from_dict(payload)

    def save_settings(self, settings: AppSettings) -> None:
        self.set_active_settings(settings)
        self.settings_path.write_text(json.dumps(settings.to_dict(), indent=2), encoding="utf-8")

    def load_worker_state(self) -> WorkerState:
        if not self.worker_state_path.exists():
            return WorkerState()
        try:
            payload = json.loads(self.worker_state_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return WorkerState()
        return WorkerState.from_dict(payload)

    def save_worker_state(self, state: WorkerState) -> None:
        self.worker_state_path.write_text(json.dumps(state.to_dict(), indent=2), encoding="utf-8")

    def load_deals(self) -> dict[int, ManagedDeal]:
        if not self.deals_path.exists():
            return {}
        try:
            payload = json.loads(self.deals_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return {}
        return {int(key): ManagedDeal.from_dict(value) for key, value in dict(payload).items()}

    def save_deals(self, deals: dict[int, ManagedDeal]) -> None:
        payload = {str(ticket): deal.to_dict() for ticket, deal in deals.items()}
        self.deals_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def load_positions(self) -> list[PositionSnapshot]:
        if not self.positions_path.exists():
            return []
        try:
            payload = json.loads(self.positions_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return []
        return [PositionSnapshot.from_dict(item) for item in list(payload)]

    def save_positions(self, positions: list[PositionSnapshot]) -> None:
        payload = [item.to_dict() for item in positions]
        self.positions_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def load_sizing_backups(self) -> dict[str, dict[str, Any]]:
        if not self.sizing_path.exists():
            return {}
        try:
            payload = json.loads(self.sizing_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return {}
        output: dict[str, dict[str, Any]] = {}
        for symbol, side_rows in dict(payload).items():
            symbol_key = str(symbol).strip().upper()
            if not symbol_key:
                continue
            output[symbol_key] = {
                str(side).strip().upper(): dict(row or {})
                for side, row in dict(side_rows or {}).items()
                if str(side).strip()
            }
        return output

    def save_sizing_backups(self, backups: dict[str, dict[str, Any]]) -> None:
        clean: dict[str, dict[str, Any]] = {}
        for symbol, side_rows in dict(backups or {}).items():
            symbol_key = str(symbol).strip().upper()
            if not symbol_key:
                continue
            clean[symbol_key] = {
                str(side).strip().upper(): dict(row or {})
                for side, row in dict(side_rows or {}).items()
                if str(side).strip()
            }
        self.sizing_path.write_text(json.dumps(clean, indent=2), encoding="utf-8")

    def symbol_file(self, symbol: str, timeframe: str = "M15") -> Path:
        return self.symbol_dir / f"{symbol}_{timeframe}.parquet"

    def load_symbol_data(
        self,
        symbol: str,
        timeframe: str = "M15",
        columns: list[str] | None = None,
        safe_copy: bool = False,
    ) -> pd.DataFrame:
        path = self.symbol_file(symbol, timeframe)
        if not path.exists():
            return pd.DataFrame()
        read_path = path
        temp_copy: Path | None = None
        if safe_copy:
            temp_copy = self.output_dir / f"{path.stem}.{uuid.uuid4().hex}.read.parquet"
            shutil.copy2(path, temp_copy)
            read_path = temp_copy
        try:
            frame = pd.read_parquet(read_path, columns=columns)
        finally:
            if temp_copy is not None:
                try:
                    temp_copy.unlink()
                except OSError:
                    pass
        for column in ["open_time", "Win Time", "Lost Time"]:
            if column in frame.columns:
                frame[column] = pd.to_datetime(frame[column], errors="coerce")
        text_columns = ["Pattern", "B/S", "Status", "Hook", *[column for column in frame.columns if str(column).startswith("Pack")]]
        for column in text_columns:
            if column in frame.columns:
                frame[column] = frame[column].map(lambda value: "" if value is None or pd.isna(value) else str(value))
        return frame

    def save_symbol_data(self, symbol: str, frame: pd.DataFrame, timeframe: str = "M15") -> Path:
        path = self.symbol_file(symbol, timeframe)
        temp_path = path.with_suffix(f"{path.suffix}.{uuid.uuid4().hex}.tmp")
        clean = self._normalize_symbol_frame_for_storage(frame.reset_index(drop=True))
        try:
            clean.to_parquet(temp_path, index=False)
        except (pa.ArrowTypeError, pa.ArrowInvalid):
            fallback = self._normalize_symbol_frame_for_parquet_fallback(clean)
            fallback.to_parquet(temp_path, index=False)
        last_error: Exception | None = None
        for attempt in range(self.SAVE_RETRY_ATTEMPTS):
            try:
                os.replace(temp_path, path)
                return path
            except PermissionError as exc:
                last_error = exc
                if attempt >= self.SAVE_RETRY_ATTEMPTS - 1:
                    break
                time.sleep(self.SAVE_RETRY_DELAY_SECONDS * (attempt + 1))
        try:
            if temp_path.exists():
                temp_path.unlink()
        except OSError:
            pass
        if last_error is not None:
            raise last_error
        return path

    def _normalize_symbol_frame_for_storage(self, frame: pd.DataFrame) -> pd.DataFrame:
        clean = frame.copy()

        int_columns = ["1st", "6th"]
        float_columns = ["open", "high", "low", "close", "6th_Close", "Change", "W/L", "Drop", "Risk"]
        datetime_columns = ["open_time", "Win Time", "Lost Time"]
        text_columns = ["Pattern", "B/S", "Status", *[column for column in clean.columns if str(column).startswith("Pack")]]

        for column in int_columns:
            if column in clean.columns:
                if not pd.api.types.is_integer_dtype(clean[column]):
                    clean[column] = pd.to_numeric(clean[column], errors="coerce")
                clean[column] = clean[column].astype("Int64")

        for column in float_columns:
            if column in clean.columns:
                if not pd.api.types.is_numeric_dtype(clean[column]):
                    clean[column] = pd.to_numeric(clean[column], errors="coerce")

        for column in datetime_columns:
            if column in clean.columns:
                if not pd.api.types.is_datetime64_any_dtype(clean[column]):
                    clean[column] = pd.to_datetime(clean[column], errors="coerce")

        if "Hook" in clean.columns:
            clean["Hook"] = self._normalize_hook_column(clean["Hook"])

        for column in text_columns:
            if column in clean.columns:
                clean[column] = self._normalize_text_column(clean[column])

        return clean

    def _normalize_text_column(self, series: pd.Series) -> pd.Series:
        return series.fillna("").astype("string")

    def _normalize_hook_column(self, series: pd.Series) -> pd.Series:
        if pd.api.types.is_datetime64_any_dtype(series):
            return series.map(lambda value: "" if pd.isna(value) else pd.Timestamp(value).isoformat()).astype("string")

        output = series.astype("object").where(series.notna(), "")
        timestamp_mask = output.map(lambda value: isinstance(value, (pd.Timestamp, datetime)))
        if timestamp_mask.any():
            output.loc[timestamp_mask] = output.loc[timestamp_mask].map(lambda value: pd.Timestamp(value).isoformat())
        return output.astype("string")

    def _serialize_hook_value(self, value: Any) -> str:
        if value is None or pd.isna(value):
            return ""
        if isinstance(value, pd.Timestamp):
            return value.isoformat()
        parsed = pd.to_datetime(value, errors="coerce")
        if not pd.isna(parsed):
            return parsed.isoformat()
        return str(value)

    def _normalize_symbol_frame_for_parquet_fallback(self, frame: pd.DataFrame) -> pd.DataFrame:
        fallback = frame.copy()
        for column in fallback.columns:
            if pd.api.types.is_datetime64_any_dtype(fallback[column]):
                continue
            if pd.api.types.is_numeric_dtype(fallback[column]):
                continue
            fallback[column] = fallback[column].map(lambda value: "" if value is None or pd.isna(value) else str(value))
        return fallback

    def log_event(self, event: str, payload: dict[str, Any]) -> None:
        record = {
            "event": event,
            "payload": payload,
            "time": datetime.now(timezone.utc).isoformat(),
        }
        with self.events_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=True) + "\n")

    def list_recent_events(self, limit: int = 200) -> list[dict[str, Any]]:
        if not self.events_path.exists():
            return []
        lines = self.events_path.read_text(encoding="utf-8").splitlines()
        output: list[dict[str, Any]] = []
        for line in lines[-int(limit):]:
            try:
                output.append(json.loads(line))
            except json.JSONDecodeError:
                continue
        return output
