from __future__ import annotations

from datetime import datetime, timezone
import os
from pathlib import Path
import time
import traceback
from typing import Any

import pandas as pd

from .bs_rules import all_ultimate_rules, is_ultimate_bs_rule_mode
from .engine import (
    append_live_row,
    build_existing_row_snapshot,
    build_full_get_dataset,
    build_live_snapshot,
    dataset_overview,
    effective_history_length,
    latest_nonblank,
)
from .models import AppSettings, ManagedDeal, MirrorSettings, PositionSnapshot, SymbolRuntimeState, SymbolSettings, WorkerState
from .mt5_client import MT5Client, MT5Credentials
from .storage import AppStorage
from .strategy import build_strategy_levels, evaluate_strategy_position
from .constants import INTERNAL_ORDER_DEVIATION, INTERNAL_ORDER_MAGIC


class ExecutorWorker:
    ORDER_COOLDOWN_BARS = 6
    BOOTSTRAP_RETRY_SECONDS = 300

    def __init__(self, root: Path) -> None:
        self.root = root
        self.storage = AppStorage(root)
        self.client = MT5Client()
        self._connection_signature: tuple[str, str, str, bool] | None = None

    def run_forever(self) -> None:
        while True:
            settings = self.storage.load_settings()
            self.storage.set_active_settings(settings)
            try:
                self.run_once(settings)
            except Exception as exc:
                self._handle_worker_exception(exc)
            time.sleep(max(1, int(settings.mirror.worker_poll_seconds)))

    def run_once(self, settings: AppSettings | None = None) -> WorkerState:
        settings = settings or self.storage.load_settings()
        self.storage.set_active_settings(settings)
        worker_state = self.storage.load_worker_state()
        self._mark_worker_state(worker_state, phase="polling")
        self.storage.save_worker_state(worker_state)
        enabled_symbols = [symbol for symbol in settings.watchlist if settings.symbols.get(symbol) and settings.symbols[symbol].enabled]

        if not enabled_symbols:
            worker_state.connection_ok = False
            worker_state.connection_message = "No enabled symbols configured."
            self._mark_worker_state(worker_state, phase="idle")
            worker_state.last_cycle_completed_at = worker_state.heartbeat_at
            self.storage.save_worker_state(worker_state)
            self.storage.save_positions([])
            return worker_state

        connection = self._connect_if_needed(settings.mirror)
        worker_state.connection_ok = bool(connection.get("ok"))
        worker_state.connection_message = str(connection.get("message") or "")
        self._mark_worker_state(worker_state, phase="connected")

        if not connection.get("ok"):
            self._mark_worker_state(worker_state, phase="error")
            worker_state.last_cycle_completed_at = worker_state.heartbeat_at
            self.storage.save_worker_state(worker_state)
            return worker_state

        due_candidates = self._collect_due_candidates(settings, worker_state, enabled_symbols)
        if due_candidates:
            self._refresh_sizing_backups(settings, enabled_symbols)
        bootstrap_candidates = [
            candidate
            for candidate in due_candidates
            if str(candidate.get("candidate_reason") or "") in {"bootstrap", "invalid_dataset_time"}
        ]
        if bootstrap_candidates:
            self._run_refresh_candidates(settings, worker_state, bootstrap_candidates)
            self._mark_worker_state(worker_state, phase="idle")
            worker_state.last_cycle_completed_at = worker_state.heartbeat_at
            worker_state.last_exception_message = ""
            self.storage.save_worker_state(worker_state)
            return worker_state

        self._mark_worker_state(worker_state, phase="monitor_positions")
        self.storage.save_worker_state(worker_state)
        self.monitor_positions(settings)

        if not due_candidates:
            self._mark_worker_state(worker_state, phase="idle")
            worker_state.last_cycle_completed_at = worker_state.heartbeat_at
            worker_state.last_exception_message = ""
            self.storage.save_worker_state(worker_state)
            return worker_state

        self._run_refresh_candidates(settings, worker_state, due_candidates)
        self._mark_worker_state(worker_state, phase="idle")
        worker_state.last_cycle_completed_at = worker_state.heartbeat_at
        worker_state.last_exception_message = ""
        self.storage.save_worker_state(worker_state)
        return worker_state

    def _run_refresh_candidates(
        self,
        settings: AppSettings,
        worker_state: WorkerState,
        due_candidates: list[dict[str, Any]],
    ) -> None:
        self._mark_worker_state(worker_state, phase="planning")
        worker_state.last_cycle_started_at = worker_state.heartbeat_at
        self.storage.save_worker_state(worker_state)
        refresh_plans = self._build_symbol_refresh_plans(settings, worker_state, due_candidates)
        for plan in refresh_plans:
            phase = "bootstrap_symbol" if str(plan.get("reason") or "") in {"bootstrap", "invalid_dataset_time"} else "refresh_symbol"
            self._mark_worker_state(worker_state, phase=phase, active_symbol=str(plan["symbol"]))
            self.storage.save_worker_state(worker_state)
            try:
                self.refresh_symbol(
                    plan["symbol_settings"],
                    plan["runtime"],
                    settings.mirror,
                    quick_rates=plan["quick_rates"],
                )
            except Exception as exc:
                runtime = plan["runtime"]
                runtime.worker_message = f"Refresh failed: {type(exc).__name__}: {exc}"
                runtime.updated_at = self._utcnow_iso()
                self.storage.log_event(
                    "refresh_symbol_error",
                    {
                        "symbol": str(plan["symbol"]),
                        "message": f"{type(exc).__name__}: {exc}",
                    },
                )
            finally:
                self.storage.save_worker_state(worker_state)

    def _collect_due_candidates(
        self,
        settings: AppSettings,
        worker_state: WorkerState,
        enabled_symbols: list[str],
    ) -> list[dict[str, Any]]:
        candidates: list[dict[str, Any]] = []

        for index, symbol in enumerate(enabled_symbols):
            symbol_settings = settings.symbols[symbol]
            runtime = worker_state.ensure_symbol(symbol)
            dataset = self.storage.load_symbol_data(
                symbol_settings.symbol,
                symbol_settings.timeframe,
                columns=["open_time"],
            )

            candidate_reason = ""
            if dataset.empty:
                if not self._bootstrap_retry_due(runtime):
                    continue
                quick_rates = self.client.get_rates(symbol_settings.symbol, symbol_settings.timeframe, 3)
                candidate_reason = "bootstrap"
            else:
                quick_rates = self.client.get_rates(symbol_settings.symbol, symbol_settings.timeframe, 3)
                last_file_time = pd.to_datetime(dataset["open_time"].iloc[-1], errors="coerce")
                if pd.isna(last_file_time):
                    if not self._bootstrap_retry_due(runtime):
                        continue
                    candidate_reason = "invalid_dataset_time"
                elif not quick_rates.empty and len(quick_rates) >= 2:
                    latest_closed_time = pd.to_datetime(quick_rates.iloc[-2]["open_time"], errors="coerce")
                    if not pd.isna(latest_closed_time) and latest_closed_time > last_file_time:
                        candidate_reason = "new_closed_bar"

            if not candidate_reason:
                continue

            candidates.append(
                {
                    "symbol": symbol,
                    "symbol_settings": symbol_settings,
                    "runtime": runtime,
                    "quick_rates": quick_rates,
                    "candidate_reason": candidate_reason,
                    "index": index,
                }
            )

        return candidates

    def _bootstrap_retry_due(self, runtime: SymbolRuntimeState) -> bool:
        message = str(runtime.worker_message or "")
        retry_messages = (
            "MT5 did not return history",
            "MT5 did not return enough full history",
            "Full history build returned no rows",
        )
        if not message.startswith(retry_messages):
            return True

        updated_at = pd.to_datetime(runtime.updated_at, utc=True, errors="coerce")
        if pd.isna(updated_at):
            return True

        elapsed = (pd.Timestamp.now(tz="UTC") - updated_at).total_seconds()
        return elapsed >= self.BOOTSTRAP_RETRY_SECONDS

    def refresh_symbol(
        self,
        symbol_settings: SymbolSettings,
        runtime: SymbolRuntimeState,
        mirror: MirrorSettings,
        quick_rates: pd.DataFrame | None = None,
    ) -> dict[str, Any]:
        self._touch_worker_heartbeat("refresh_symbol", symbol_settings.symbol)
        dataset = self.storage.load_symbol_data(symbol_settings.symbol, symbol_settings.timeframe)
        report: dict[str, Any] = {
            "ok": False,
            "symbol": symbol_settings.symbol,
            "message": "",
            "snapshot": None,
            "new_bar_appended": False,
        }
        execution_snapshot: dict[str, Any] | None = None

        if dataset.empty:
            bootstrap = self.bootstrap_symbol(symbol_settings, runtime)
            report.update(bootstrap)
            return report

        last_file_time = pd.to_datetime(dataset["open_time"].iloc[-1], errors="coerce")
        if pd.isna(last_file_time):
            bootstrap = self.bootstrap_symbol(symbol_settings, runtime)
            report.update(bootstrap)
            return report

        quick_rates = quick_rates.copy() if quick_rates is not None else self.client.get_rates(symbol_settings.symbol, symbol_settings.timeframe, 3)
        if quick_rates.empty or len(quick_rates) < 2:
            report["message"] = "MT5 did not return enough recent bars."
            runtime.worker_message = report["message"]
            runtime.updated_at = self._utcnow_iso()
            return report

        closed_rates = quick_rates.iloc[:-1].copy()
        latest_closed = closed_rates.iloc[-1].copy()
        latest_closed_time = pd.to_datetime(latest_closed["open_time"], errors="coerce")
        if pd.isna(latest_closed_time) or latest_closed_time <= last_file_time:
            report["ok"] = True
            report["message"] = "Waiting for next closed bar."
            self._update_runtime_overview(runtime, dataset, symbol_settings.history_length)
            runtime.worker_message = report["message"]
            runtime.updated_at = self._utcnow_iso()
            return report

        timeframe_delta = self._timeframe_delta(symbol_settings.timeframe)
        if len(dataset) >= 6 and latest_closed_time == last_file_time + timeframe_delta:
            snapshot = build_live_snapshot(
                dataset,
                latest_closed,
                symbol_settings.history_length,
                symbol_settings.target_frame(),
                symbol_settings.default_side,
                bs_rule_mode=symbol_settings.bs_rule_mode,
            )
            updated = append_live_row(
                dataset,
                snapshot,
                effective_history_length(symbol_settings.history_length, symbol_settings.bs_rule_mode),
            )
            mode = "live"
            execution_snapshot = snapshot
        else:
            mode = "catch-up"
            range_end = None
            latest_rate_time = pd.NaT
            if quick_rates is not None and not quick_rates.empty and "open_time" in quick_rates.columns:
                latest_rate_time = pd.to_datetime(quick_rates["open_time"].iloc[-1], errors="coerce")
            if not pd.isna(latest_rate_time):
                # MT5 bar timestamps follow the broker server clock. Use the latest
                # broker bar time instead of the PC UTC clock, otherwise catch-up can
                # never reach brokers whose server time is ahead of UTC.
                range_end = (latest_rate_time + timeframe_delta).to_pydatetime()
            recent_rates = self.client.get_rates_range(
                symbol_settings.symbol,
                symbol_settings.timeframe,
                (last_file_time - (timeframe_delta * 2)).to_pydatetime(),
                date_to=range_end,
            )
            if recent_rates.empty or "open_time" not in recent_rates.columns:
                self._touch_worker_heartbeat("refresh_symbol", symbol_settings.symbol)
                recent_rates = self.client.download_full_history(symbol_settings.symbol, symbol_settings.timeframe)
                if recent_rates.empty or "open_time" not in recent_rates.columns:
                    report["message"] = "MT5 did not return catch-up history."
                    runtime.worker_message = report["message"]
                    runtime.updated_at = self._utcnow_iso()
                    return report
            closed_delta = recent_rates.iloc[:-1].copy() if len(recent_rates) > 1 else recent_rates.copy()
            new_rows = closed_delta.loc[pd.to_datetime(closed_delta["open_time"], errors="coerce") > last_file_time].copy()
            if new_rows.empty:
                report["ok"] = True
                report["message"] = "Waiting for next closed bar."
                self._update_runtime_overview(runtime, dataset, symbol_settings.history_length)
                runtime.worker_message = report["message"]
                runtime.updated_at = self._utcnow_iso()
                return report

            new_rows = new_rows.sort_values("open_time").reset_index(drop=True)
            updated = dataset.copy()
            snapshot = None
            current_last_time = last_file_time
            incremental_ok = len(updated) >= 6
            appended_start_index = len(updated)

            if incremental_ok:
                for _, new_bar in new_rows.iterrows():
                    row_time = pd.to_datetime(new_bar["open_time"], errors="coerce")
                    if pd.isna(row_time):
                        incremental_ok = False
                        break

                    snapshot = build_live_snapshot(
                        updated,
                        new_bar,
                        symbol_settings.history_length,
                        symbol_settings.target_frame(),
                        symbol_settings.default_side,
                        bs_rule_mode=symbol_settings.bs_rule_mode,
                    )
                    updated = append_live_row(
                        updated,
                        snapshot,
                        effective_history_length(symbol_settings.history_length, symbol_settings.bs_rule_mode),
                    )
                    current_last_time = row_time
                    self._touch_worker_heartbeat("refresh_symbol", symbol_settings.symbol)

                if incremental_ok and snapshot is not None:
                    self._touch_worker_heartbeat("refresh_symbol", symbol_settings.symbol)

            if incremental_ok and snapshot is not None:
                mode = "catch-up"
            else:
                self._touch_worker_heartbeat("refresh_symbol", symbol_settings.symbol)
                market_df = pd.concat([self._market_from_dataset(dataset), new_rows], ignore_index=True)
                market_df = market_df.drop_duplicates(subset=["open_time"], keep="last").sort_values("open_time").reset_index(drop=True)
                updated, _ = build_full_get_dataset(
                    market_df,
                    history_length=symbol_settings.history_length,
                    default_side=symbol_settings.default_side,
                    buy_win=symbol_settings.buy_win,
                    buy_lose=symbol_settings.buy_lose,
                    target_df=symbol_settings.target_frame(),
                    progress=self._heartbeat_progress_callback(symbol_settings.symbol),
                    include_win_lose=False,
                    bs_rule_mode=symbol_settings.bs_rule_mode,
                )
                self._touch_worker_heartbeat("refresh_symbol", symbol_settings.symbol)
                snapshot = build_existing_row_snapshot(updated, len(updated) - 1, symbol_settings.history_length)
                mode = "rebuild"

            execution_snapshot = snapshot
            if len(updated) > appended_start_index and "B/S" in updated.columns:
                new_slice = updated.iloc[appended_start_index:].copy()
                decision_mask = new_slice["B/S"].fillna("").astype(str).str.strip().ne("")
                if decision_mask.any():
                    signal_index = int(new_slice.index[decision_mask][-1])
                    execution_snapshot = build_existing_row_snapshot(updated, signal_index, symbol_settings.history_length)

        report["snapshot"] = snapshot
        report["new_bar_appended"] = True

        active_snapshot = execution_snapshot or snapshot
        decision = str(active_snapshot.get("decision") or "").strip()
        execution: dict[str, Any] | None = None
        if decision:
            if mode == "live":
                runtime.last_signal_side = decision
                runtime.last_signal_bar_open = pd.Timestamp(active_snapshot["new_row"]["open_time"]).isoformat()
                runtime.last_signal_price = float(active_snapshot.get("signal_price") or active_snapshot["new_row"]["close"])
                execution = self._handle_entry(symbol_settings, runtime, mirror, active_snapshot)
                report["order_result"] = execution
            else:
                report["message"] = f"{self._mode_prefix(mode)} Signal {decision} found on backfilled bar; execution skipped."
                self.storage.log_event(
                    "catchup_signal_skipped",
                    {
                        "symbol": symbol_settings.symbol,
                        "decision": decision,
                        "row_time": pd.Timestamp(active_snapshot["new_row"]["open_time"]).isoformat(),
                        "mode": mode,
                    },
                )
        else:
            report["message"] = f"{self._mode_prefix(mode)} No Buy/Sell signal."

        save_error: Exception | None = None
        try:
            self.storage.save_symbol_data(symbol_settings.symbol, updated, symbol_settings.timeframe)
            self._update_runtime_overview(runtime, updated, symbol_settings.history_length)
            runtime.last_closed_bar_time = pd.Timestamp(snapshot["new_row"]["open_time"]).isoformat()
        except Exception as exc:
            save_error = exc
            self.storage.log_event(
                "refresh_symbol_save_error",
                {
                    "symbol": symbol_settings.symbol,
                    "message": f"{type(exc).__name__}: {exc}",
                },
            )

        runtime.updated_at = self._utcnow_iso()
        if decision and execution is not None:
            report["message"] = f"{self._mode_prefix(mode)} {execution['message']}"
        if save_error is not None:
            suffix = f" Dataset save failed: {type(save_error).__name__}: {save_error}"
            report["message"] = (report["message"] or f"{self._mode_prefix(mode)} No Buy/Sell signal.") + suffix

        runtime.worker_message = report["message"]
        execution_ok = True if execution is None else bool(execution.get("ok"))
        report["ok"] = execution_ok if save_error is None else (execution_ok and execution is not None)
        self.storage.log_event(
            "refresh_symbol",
            {
                "symbol": symbol_settings.symbol,
                "decision": decision,
                "message": report["message"],
                "mode": mode,
            },
        )
        return report

    def _build_symbol_refresh_plans(
        self,
        settings: AppSettings,
        worker_state: WorkerState,
        due_candidates: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        plans: list[dict[str, Any]] = []

        for candidate in due_candidates:
            symbol = str(candidate["symbol"])
            symbol_settings = candidate["symbol_settings"]
            runtime = candidate["runtime"]
            quick_rates = candidate["quick_rates"]
            candidate_reason = str(candidate.get("candidate_reason") or "")
            if candidate_reason in {"bootstrap", "invalid_dataset_time"}:
                priority, reason = 400, candidate_reason
            else:
                priority, reason = self._symbol_refresh_priority(symbol_settings, quick_rates, runtime)
            plans.append(
                {
                    "symbol": symbol,
                    "symbol_settings": symbol_settings,
                    "runtime": runtime,
                    "quick_rates": quick_rates,
                    "priority": priority,
                    "reason": reason,
                    "index": int(candidate["index"]),
                }
            )

        plans.sort(key=lambda item: (-int(item["priority"]), int(item["index"])))

        self.storage.log_event(
            "refresh_order",
            {
                "symbols": [
                    {
                        "symbol": plan["symbol"],
                        "priority": int(plan["priority"]),
                        "reason": str(plan["reason"]),
                        "bs_rule_mode": str(plan["symbol_settings"].bs_rule_mode or ""),
                    }
                    for plan in plans
                ]
            },
        )
        return plans

    def _symbol_refresh_priority(
        self,
        symbol_settings: SymbolSettings,
        quick_rates: pd.DataFrame,
        runtime: SymbolRuntimeState,
    ) -> tuple[int, str]:
        recent_columns = ["1st", "open_time", "open", "high", "low", "close", "Pattern", "B/S"]
        file_recent_rows = self.storage.load_symbol_data(
            symbol_settings.symbol,
            symbol_settings.timeframe,
            columns=recent_columns,
        ).tail(6)
        runtime_recent_rows = pd.DataFrame(list(runtime.recent_rows or []))
        using_file_recent_rows = not file_recent_rows.empty
        recent_rows = file_recent_rows if using_file_recent_rows else runtime_recent_rows
        if recent_rows.empty:
            return 100, "enabled:no_recent_rows"

        if "open_time" in recent_rows.columns:
            recent_rows["open_time"] = pd.to_datetime(recent_rows["open_time"], errors="coerce")
        for column in ["open", "high", "low", "close"]:
            if column in recent_rows.columns:
                recent_rows[column] = pd.to_numeric(recent_rows[column], errors="coerce")

        last_file_time = pd.to_datetime(recent_rows["open_time"].iloc[-1], errors="coerce") if "open_time" in recent_rows.columns and not recent_rows.empty else pd.NaT
        if pd.isna(last_file_time):
            return 100, "enabled:invalid_dataset_time"

        if quick_rates.empty or len(quick_rates) < 2:
            return 100, "enabled:no_recent_rates"

        closed_rates = quick_rates.iloc[:-1].copy()
        if closed_rates.empty:
            return 100, "enabled:no_closed_preview_bar"

        latest_closed = closed_rates.iloc[-1].copy()
        latest_closed_time = pd.to_datetime(latest_closed["open_time"], errors="coerce")
        if pd.isna(latest_closed_time) or latest_closed_time <= last_file_time:
            return 0, "waiting_for_next_closed_bar"

        timeframe_delta = self._timeframe_delta(symbol_settings.timeframe)
        if latest_closed_time != last_file_time + timeframe_delta:
            return 100, "enabled:missed_bar_catchup"

        if len(recent_rows) < 6:
            return 100, "enabled:not_enough_history_for_preview"

        try:
            snapshot = build_live_snapshot(
                recent_rows,
                latest_closed,
                symbol_settings.history_length,
                symbol_settings.target_frame(),
                symbol_settings.default_side,
                last_pack_override=None if using_file_recent_rows else runtime.last_history,
                last_bs_override=None if using_file_recent_rows else runtime.last_bs,
                bs_rule_mode=symbol_settings.bs_rule_mode,
            )
        except Exception:
            return 100, "enabled:preview_failed"

        decision = str(snapshot.get("decision") or "").strip()
        pattern = str(snapshot.get("new_row", {}).get("Pattern") or "").strip()
        preview_frame = append_live_row(
            recent_rows,
            snapshot,
            effective_history_length(symbol_settings.history_length, symbol_settings.bs_rule_mode),
        )
        open_decision = ""
        open_pattern = ""
        try:
            open_snapshot = build_live_snapshot(
                preview_frame,
                quick_rates.iloc[-1].copy(),
                symbol_settings.history_length,
                symbol_settings.target_frame(),
                symbol_settings.default_side,
                bs_rule_mode=symbol_settings.bs_rule_mode,
            )
            open_decision = str(open_snapshot.get("decision") or "").strip()
            open_pattern = str(open_snapshot.get("new_row", {}).get("Pattern") or "").strip()
        except Exception:
            pass

        detail_parts: list[str] = []
        if decision:
            detail_parts.append(f"closed_bs:{decision}")
        if open_decision:
            detail_parts.append(f"next_bs:{open_decision}")
        if pattern:
            detail_parts.append(f"closed_pattern:{pattern}")
        if open_pattern:
            detail_parts.append(f"next_pattern:{open_pattern}")
        detail = " | ".join(detail_parts)

        has_bs = bool(decision or open_decision)
        has_pattern = bool(pattern or open_pattern or has_bs)
        if has_bs:
            return 300, f"enabled+pattern+bs{': ' + detail if detail else ''}"
        if has_pattern:
            return 200, f"enabled+pattern{': ' + detail if detail else ''}"
        return 100, "enabled"

    def _open_bar_priority(
        self,
        symbol_settings: SymbolSettings,
        preview_frame: pd.DataFrame,
        open_bar: pd.Series,
        current_pack_text: str = "",
    ) -> tuple[int, str]:
        if preview_frame.empty:
            return 0, "open_preview_unavailable"

        try:
            open_snapshot = build_live_snapshot(
                preview_frame,
                open_bar,
                symbol_settings.history_length,
                symbol_settings.target_frame(),
                symbol_settings.default_side,
                bs_rule_mode=symbol_settings.bs_rule_mode,
            )
        except Exception:
            return 0, "open_preview_failed"

        open_decision = str(open_snapshot.get("decision") or "").strip()
        open_pattern = str(open_snapshot.get("new_row", {}).get("Pattern") or "").strip()

        if open_decision:
            return 190, f"open_decision:{open_decision}"

        active_pack_text = str(current_pack_text or "").strip() or self._current_pack_text(preview_frame, symbol_settings.history_length)
        missing_patterns = self._missing_next_patterns(symbol_settings, active_pack_text)
        if not missing_patterns:
            if open_pattern:
                return 120, f"open_pattern:{open_pattern}"
            return 0, "open_no_target_match"

        missing_reason = f"missing_patterns:{'/'.join(sorted(missing_patterns))}"
        distances: list[tuple[str, float]] = []
        for missing_pattern in sorted(missing_patterns):
            distance = self._distance_to_pattern(preview_frame, open_bar, missing_pattern)
            if distance is not None:
                distances.append((missing_pattern, float(distance)))

        if not distances:
            if open_pattern:
                return 130, f"{missing_reason} | open_pattern:{open_pattern}"
            return 130, missing_reason

        best_pattern, best_distance = min(distances, key=lambda item: item[1])
        if best_distance <= 0:
            return 180, f"open_matches_missing:{best_pattern}"
        if best_distance <= 0.001:
            return 170, f"open_near_missing:{best_pattern}@{best_distance:.4%}"
        if best_distance <= 0.003:
            return 160, f"open_possible_missing:{best_pattern}@{best_distance:.4%}"
        return 140, f"open_far_missing:{best_pattern}@{best_distance:.4%}"

    def _current_pack_text(self, dataset: pd.DataFrame, history_length: int) -> str:
        if dataset.empty:
            return ""
        pack_column = f"Pack{int(history_length)}"
        pack_columns = [column for column in dataset.columns if str(column).startswith("Pack")]
        if pack_column not in dataset.columns and pack_columns:
            pack_column = pack_columns[-1]
        if not pack_column or pack_column not in dataset.columns:
            return ""
        return latest_nonblank(dataset[pack_column])

    def _missing_next_patterns(self, symbol_settings: SymbolSettings, current_pack_text: str) -> set[str]:
        current_tokens = self._pack_tokens(current_pack_text)
        target_frame = symbol_settings.target_frame()
        if is_ultimate_bs_rule_mode(symbol_settings.bs_rule_mode):
            rule_values = all_ultimate_rules(symbol_settings.bs_rule_mode)
        else:
            rule_values = [
                str(raw_value)
                for column in target_frame.columns
                for raw_value in target_frame[column].fillna("").astype(str).tolist()
            ]
        missing: set[str] = set()

        for raw_value in rule_values:
            tokens = self._pack_tokens(raw_value)
            if not tokens:
                continue
            if len(tokens) == 1:
                missing.add(tokens[0])
                continue
            suffix = tokens[1:]
            if current_tokens[: len(suffix)] == suffix:
                missing.add(tokens[0])
        return missing

    def _distance_to_pattern(self, dataset: pd.DataFrame, bar: pd.Series, pattern: str) -> float | None:
        recent_rows = dataset.tail(6).iloc[::-1].reset_index(drop=True)
        if len(recent_rows) < 6:
            return None

        desired = str(pattern or "").strip()
        if not desired:
            return None

        react_row = recent_rows.iloc[5]
        if str(react_row.get("Pattern") or "").strip() in {"Up", "Down"}:
            return 0.0 if desired == "React" else None

        prior_patterns = [str(value).strip() for value in recent_rows.iloc[:5]["Pattern"].tolist() if str(value).strip()]
        if prior_patterns:
            return None

        anchor = recent_rows.iloc[4]
        anchor_open = float(anchor["open"])
        anchor_close = float(anchor["close"])
        bar_open = float(bar["open"])
        current_price = float(bar["close"])

        intervals = self._pattern_intervals(anchor_open, anchor_close, bar_open)
        target_intervals = intervals.get(desired)
        if not target_intervals:
            return None

        best_distance: float | None = None
        for lower, upper in target_intervals:
            clipped = min(max(current_price, lower), upper)
            distance = abs(clipped - current_price) / current_price if current_price else abs(clipped - current_price)
            best_distance = distance if best_distance is None else min(best_distance, distance)
        return best_distance

    def _pattern_intervals(self, anchor_open: float, anchor_close: float, bar_open: float) -> dict[str, list[tuple[float, float]]]:
        epsilon = max(abs(bar_open), abs(anchor_open), abs(anchor_close), 1.0) * 1e-9
        intervals: dict[str, list[tuple[float, float]]] = {}

        if anchor_open < anchor_close:
            up_lower = max(anchor_close, bar_open) + epsilon
            intervals["Up"] = [(up_lower, float("inf"))]

            stop_lower = max(anchor_open, bar_open + epsilon)
            stop_upper = anchor_close
            if stop_lower <= stop_upper:
                intervals["Stop"] = [(stop_lower, stop_upper)]

            in_lower = bar_open + epsilon
            in_upper = anchor_open - epsilon
            if in_lower <= in_upper:
                intervals["In"] = [(in_lower, in_upper)]
        else:
            down_upper = min(anchor_close, bar_open) - epsilon
            intervals["Down"] = [(-float("inf"), down_upper)]

            stop_lower = anchor_close
            stop_upper = min(anchor_open, bar_open - epsilon)
            if stop_lower <= stop_upper:
                intervals["Stop"] = [(stop_lower, stop_upper)]

            in_lower = anchor_open + epsilon
            in_upper = bar_open - epsilon
            if in_lower <= in_upper:
                intervals["In"] = [(in_lower, in_upper)]

        return intervals

    def _pack_tokens(self, raw_value: str) -> list[str]:
        return [piece.strip() for piece in str(raw_value or "").split("<") if piece.strip()]

    def _refresh_sizing_backups(self, settings: AppSettings, enabled_symbols: list[str]) -> None:
        backups = self.storage.load_sizing_backups()
        updated_count = 0
        skipped: list[dict[str, str]] = []

        for symbol in enabled_symbols:
            symbol_settings = settings.symbols.get(symbol)
            if symbol_settings is None or float(symbol_settings.target_profit or 0.0) <= 0.0:
                continue

            tick = self.client.get_tick(symbol_settings.symbol)
            if not tick:
                skipped.append({"symbol": symbol_settings.symbol, "reason": "no_tick"})
                continue

            for side in ["BUY", "SELL"]:
                entry_price = self._entry_price_from_tick(tick, side)
                if entry_price <= 0.0:
                    skipped.append({"symbol": symbol_settings.symbol, "side": side, "reason": "invalid_entry_price"})
                    continue

                try:
                    levels = build_strategy_levels(side, entry_price, symbol_settings.buy_win, symbol_settings.buy_lose)
                    sizing = self.client.calculate_target_profit_volume(
                        symbol=symbol_settings.symbol,
                        side=side,
                        target_profit=symbol_settings.target_profit,
                        open_price=entry_price,
                        close_price=levels.tp_price,
                    )
                except Exception as exc:
                    skipped.append({"symbol": symbol_settings.symbol, "side": side, "reason": f"{type(exc).__name__}: {exc}"})
                    continue

                if not sizing.get("ok"):
                    skipped.append({"symbol": symbol_settings.symbol, "side": side, "reason": str(sizing.get("message") or "sizing_failed")})
                    continue

                self._store_sizing_backup(backups, symbol_settings, side, sizing, entry_price, levels.tp_price)
                updated_count += 1

        if updated_count > 0:
            self.storage.save_sizing_backups(backups)
        if updated_count > 0 or skipped:
            self.storage.log_event(
                "sizing_backup_refresh",
                {
                    "updated": updated_count,
                    "skipped": skipped[:20],
                },
            )

    def _entry_price_from_tick(self, tick: dict[str, Any], side: str) -> float:
        price_key = "ask" if side.strip().upper() == "BUY" else "bid"
        try:
            return float(tick.get(price_key) or 0.0)
        except (TypeError, ValueError):
            return 0.0

    def _store_sizing_backup(
        self,
        backups: dict[str, dict[str, Any]],
        symbol_settings: SymbolSettings,
        side: str,
        sizing: dict[str, Any],
        entry_price: float,
        tp_price: float,
    ) -> None:
        symbol_key = symbol_settings.symbol.strip().upper()
        side_key = side.strip().upper()
        backups.setdefault(symbol_key, {})[side_key] = {
            "symbol": symbol_key,
            "side": side_key,
            "target_profit": abs(float(symbol_settings.target_profit or 0.0)),
            "buy_win": float(symbol_settings.buy_win),
            "buy_lose": float(symbol_settings.buy_lose),
            "entry_price": float(entry_price),
            "tp_price": float(tp_price),
            "open_price": float(sizing.get("open_price") or entry_price),
            "close_price": float(sizing.get("close_price") or tp_price),
            "volume": float(sizing.get("volume") or 0.0),
            "raw_volume": float(sizing.get("raw_volume") or 0.0),
            "expected_profit": float(sizing.get("expected_profit") or 0.0),
            "profit_per_volume": float(sizing.get("profit_per_volume") or 0.0),
            "account_currency": str(sizing.get("account_currency") or ""),
            "sizing_source": str(sizing.get("sizing_source") or ""),
            "updated_at": self._utcnow_iso(),
        }

    def _save_single_sizing_backup(
        self,
        symbol_settings: SymbolSettings,
        side: str,
        sizing: dict[str, Any],
        entry_price: float,
        tp_price: float,
    ) -> None:
        backups = self.storage.load_sizing_backups()
        self._store_sizing_backup(backups, symbol_settings, side, sizing, entry_price, tp_price)
        self.storage.save_sizing_backups(backups)

    def _sizing_backup_for(self, symbol_settings: SymbolSettings, side: str) -> dict[str, Any] | None:
        backup = self.storage.load_sizing_backups().get(symbol_settings.symbol.strip().upper(), {}).get(side.strip().upper())
        if not backup:
            return None
        if not self._numbers_close(backup.get("target_profit"), abs(float(symbol_settings.target_profit or 0.0)), 0.001):
            return None
        if not self._numbers_close(backup.get("buy_win"), float(symbol_settings.buy_win), 0.000001):
            return None
        if not self._numbers_close(backup.get("buy_lose"), float(symbol_settings.buy_lose), 0.000001):
            return None
        return backup

    def _numbers_close(self, left: Any, right: float, tolerance: float) -> bool:
        try:
            left_value = float(left)
        except (TypeError, ValueError):
            return False
        return abs(left_value - float(right)) <= float(tolerance)

    def bootstrap_symbol(self, symbol_settings: SymbolSettings, runtime: SymbolRuntimeState) -> dict[str, Any]:
        self._touch_worker_heartbeat("bootstrap_symbol", symbol_settings.symbol)
        market_df = self.client.download_full_history(symbol_settings.symbol, symbol_settings.timeframe)
        if market_df.empty:
            message = (
                f"MT5 did not return history for `{symbol_settings.symbol}`. "
                "The symbol may not be available on this broker server; retrying in 5 minutes."
            )
            return self._bootstrap_failure(symbol_settings.symbol, runtime, message)

        closed_history = market_df.iloc[:-1].copy() if len(market_df) > 1 else market_df.copy()
        if closed_history.empty:
            message = f"MT5 did not return enough full history for `{symbol_settings.symbol}`; retrying in 5 minutes."
            return self._bootstrap_failure(symbol_settings.symbol, runtime, message)

        dataset, _ = build_full_get_dataset(
            closed_history,
            history_length=symbol_settings.history_length,
            default_side=symbol_settings.default_side,
            buy_win=symbol_settings.buy_win,
            buy_lose=symbol_settings.buy_lose,
            target_df=symbol_settings.target_frame(),
            progress=self._heartbeat_progress_callback(symbol_settings.symbol, phase="bootstrap_symbol"),
            include_win_lose=False,
            bs_rule_mode=symbol_settings.bs_rule_mode,
        )
        if dataset.empty:
            message = f"Full history build returned no rows for `{symbol_settings.symbol}`; retrying in 5 minutes."
            return self._bootstrap_failure(symbol_settings.symbol, runtime, message)

        self.storage.save_symbol_data(symbol_settings.symbol, dataset, symbol_settings.timeframe)
        self._update_runtime_overview(runtime, dataset, symbol_settings.history_length)
        runtime.last_closed_bar_time = pd.Timestamp(dataset["open_time"].iloc[-1]).isoformat()
        runtime.worker_message = f"Bootstrapped {len(dataset)} closed bars."
        runtime.updated_at = self._utcnow_iso()
        self.storage.log_event("bootstrap_symbol", {"symbol": symbol_settings.symbol, "rows": len(dataset)})
        return {"ok": True, "message": runtime.worker_message}

    def _bootstrap_failure(self, symbol: str, runtime: SymbolRuntimeState, message: str) -> dict[str, Any]:
        runtime.worker_message = message
        runtime.updated_at = self._utcnow_iso()
        self.storage.log_event("bootstrap_symbol_error", {"symbol": symbol, "message": message})
        return {"ok": False, "message": message}

    def monitor_positions(self, settings: AppSettings) -> None:
        deals = self.storage.load_deals()
        snapshots: list[PositionSnapshot] = []
        active_tickets: set[int] = set()
        worker_state = self.storage.load_worker_state()
        runtime_changed = False

        for symbol in settings.watchlist:
            symbol_settings = settings.symbols.get(symbol)
            if not symbol_settings or not symbol_settings.enabled:
                continue

            positions = self.client.get_positions(symbol=symbol_settings.symbol, magic=INTERNAL_ORDER_MAGIC)
            if not positions:
                continue

            tick = self.client.get_tick(symbol_settings.symbol)
            symbol_info = self.client.symbol_info(symbol_settings.symbol) or {}
            point_size = float(symbol_info.get("point") or 0.0)
            symbol_changed = False

            for position in positions:
                ticket = int(position["ticket"])
                active_tickets.add(ticket)
                side = self._position_side(position)
                entry_time = self._position_time(position)
                deal = deals.get(ticket)
                if deal is None:
                    matching_ticket = self._matching_deal_ticket(deals, position, symbol_settings.symbol, side)
                    if matching_ticket is not None:
                        deal = deals.pop(matching_ticket)
                        deal.ticket = ticket
                        deals[ticket] = deal
                    else:
                        deal = ManagedDeal(
                            ticket=ticket,
                            symbol=symbol_settings.symbol,
                            side=side,
                            row_number=0,
                            row_time="" if entry_time is None else pd.Timestamp(entry_time).isoformat(),
                            signal_price=float(position["price_open"]),
                            broker_entry_price=float(position["price_open"]),
                            tp_price=float(position.get("tp", 0.0) or 0.0),
                            entered_by_app=False,
                            opened_at="" if entry_time is None else pd.Timestamp(entry_time).isoformat(),
                        )
                        deals[ticket] = deal
                broker_entry_price = float(position["price_open"])
                anchor_price = broker_entry_price
                if deal and abs(float(deal.broker_entry_price or 0.0) - broker_entry_price) > max(point_size, 1e-9):
                    deal.broker_entry_price = broker_entry_price
                    symbol_changed = True
                prior_recovery_time = pd.to_datetime(deal.recovery_trigger_time, errors="coerce") if deal else pd.NaT
                prior_recovery_time_value = None if pd.isna(prior_recovery_time) else prior_recovery_time.to_pydatetime()
                current_tp = float(position.get("tp", 0.0) or 0.0)
                recovery_target_price = broker_entry_price
                broker_tp_is_recovery = current_tp > 0 and (
                    abs(current_tp - recovery_target_price) <= max(point_size, 1e-9)
                    or abs(current_tp - broker_entry_price) <= max(point_size, 1e-9)
                )
                prior_recovery_triggered = bool(deal.recovery_triggered) if deal else False
                if broker_tp_is_recovery:
                    prior_recovery_triggered = True

                state = evaluate_strategy_position(
                    symbol=symbol_settings.symbol,
                    side=side,
                    anchor_price=anchor_price,
                    entry_time=entry_time,
                    tick=tick,
                    rates_since_entry=pd.DataFrame(),
                    buy_win=symbol_settings.buy_win,
                    buy_lose=symbol_settings.buy_lose,
                    prior_recovery_triggered=prior_recovery_triggered,
                    prior_recovery_trigger_time=prior_recovery_time_value,
                    recovery_target_price=recovery_target_price,
                )
                if deal and state.mode == "recovery" and not deal.recovery_triggered:
                    deal.recovery_triggered = True
                    if state.recovery_trigger_time is not None:
                        deal.recovery_trigger_time = pd.Timestamp(state.recovery_trigger_time).isoformat()
                    else:
                        deal.recovery_trigger_time = self._utcnow_iso()
                    symbol_changed = True
                desired_tp = state.recovery_target_price if state.mode == "recovery" else state.tp_price
                needs_tp_update = desired_tp > 0 and (current_tp == 0 or abs(current_tp - desired_tp) > max(point_size, 1e-9))

                if settings.mirror.allow_live_trading and not state.should_close and needs_tp_update:
                    update_result = self.client.modify_position_targets(symbol_settings.symbol, ticket, desired_tp)
                    if update_result.get("ok"):
                        symbol_changed = True
                        self.storage.log_event(
                            "position_tp_update",
                            {"symbol": symbol_settings.symbol, "ticket": ticket, "desired_tp": desired_tp},
                        )

                if settings.mirror.allow_live_trading and state.should_close:
                    close_result = self.client.close_position(
                        symbol=symbol_settings.symbol,
                        position_ticket=ticket,
                        volume=float(position["volume"]),
                        current_side=side,
                        deviation=INTERNAL_ORDER_DEVIATION,
                        magic=INTERNAL_ORDER_MAGIC,
                        comment=f"{settings.mirror.comment} {state.close_reason or 'exit'}",
                    )
                    if close_result.get("ok"):
                        symbol_changed = True
                        self.storage.log_event(
                            "position_close",
                            {"symbol": symbol_settings.symbol, "ticket": ticket, "reason": state.close_reason or "strategy_exit"},
                        )

                snapshots.append(
                    PositionSnapshot(
                        symbol=symbol_settings.symbol,
                        ticket=ticket,
                        row_number=None if deal is None else deal.row_number,
                        row_time="" if deal is None else deal.row_time,
                        side=side,
                        signal_price=float(deal.signal_price) if deal else broker_entry_price,
                        broker_entry_price=broker_entry_price,
                        volume=float(position["volume"]),
                        profit=float(position.get("profit", 0.0)),
                        tp_on_broker=current_tp,
                        desired_tp=desired_tp,
                        mode=state.mode,
                        should_close=state.should_close,
                        close_reason=state.close_reason,
                        entered_by_app=deal is not None and deal.entered_by_app,
                        updated_at=self._utcnow_iso(),
                    )
                )

            if symbol_changed:
                dataset = self.storage.load_symbol_data(symbol_settings.symbol, symbol_settings.timeframe)
                runtime = worker_state.ensure_symbol(symbol_settings.symbol)
                if not dataset.empty:
                    self._update_runtime_overview(runtime, dataset, symbol_settings.history_length)
                runtime.updated_at = self._utcnow_iso()
                runtime_changed = True

        for ticket in list(deals.keys()):
            if ticket not in active_tickets:
                deals.pop(ticket, None)

        self.storage.save_deals(deals)
        self.storage.save_positions(snapshots)
        if runtime_changed:
            worker_state.updated_at = self._utcnow_iso()
            self.storage.save_worker_state(worker_state)

    def _handle_entry(
        self,
        symbol_settings: SymbolSettings,
        runtime: SymbolRuntimeState,
        mirror: MirrorSettings,
        snapshot: dict[str, Any],
    ) -> dict[str, Any]:
        side = str(snapshot["decision"]).strip().upper()
        tick = self.client.get_tick(symbol_settings.symbol)
        if not tick:
            return {"ok": False, "message": "Signal detected, but MT5 did not return a live tick."}
        symbol_info = self.client.symbol_info(symbol_settings.symbol) or {}
        point_size = float(symbol_info.get("point") or 0.0)

        signal_price = float(snapshot.get("signal_price") or snapshot["new_row"]["close"])
        entry_price = float(tick["ask"] if side == "BUY" else tick["bid"])
        levels = build_strategy_levels(side, entry_price, symbol_settings.buy_win, symbol_settings.buy_lose)

        if side == "BUY" and entry_price >= levels.tp_price:
            return {"ok": True, "skipped": True, "message": f"Skipped BUY on {symbol_settings.symbol}: market already beyond target."}
        if side == "SELL" and entry_price <= levels.tp_price:
            return {"ok": True, "skipped": True, "message": f"Skipped SELL on {symbol_settings.symbol}: market already beyond target."}

        if not mirror.auto_execute:
            return {
                "ok": True,
                "message": f"Signal ready: would open {side} on {symbol_settings.symbol}.",
                "planned": {
                    "side": side,
                    "signal_price": signal_price,
                    "entry_price": entry_price,
                    "tp_price": levels.tp_price,
                    "lose_trigger_price": levels.lose_trigger_price,
                    "recovery_target_price": entry_price,
                    "target_profit": symbol_settings.target_profit,
                },
            }

        if not mirror.allow_live_trading:
            return {
                "ok": True,
                "message": f"Live trading is off. Signal would open {side} on {symbol_settings.symbol}.",
                "planned": {
                    "side": side,
                    "signal_price": signal_price,
                    "entry_price": entry_price,
                    "tp_price": levels.tp_price,
                    "target_profit": symbol_settings.target_profit,
                },
            }

        cooldown = self._cooldown_status(runtime, snapshot)
        if cooldown is not None:
            return cooldown

        existing_positions = self.client.get_positions(symbol=symbol_settings.symbol, magic=INTERNAL_ORDER_MAGIC)
        if existing_positions:
            return {
                "ok": True,
                "message": f"Skipped {side} on {symbol_settings.symbol}: managed position already open.",
                "existing_positions": len(existing_positions),
                "skipped": True,
            }

        order_result = self.client.send_market_order(
            symbol=symbol_settings.symbol,
            side=side,
            deviation=INTERNAL_ORDER_DEVIATION,
            magic=INTERNAL_ORDER_MAGIC,
            comment=mirror.comment,
            tp=levels.tp_price,
            target_profit=symbol_settings.target_profit,
            backup_sizing=self._sizing_backup_for(symbol_settings, side),
        )
        if order_result.get("ok"):
            deals = self.storage.load_deals()
            request_volume = float((order_result.get("request") or {}).get("volume") or 0.0)
            order_ticket = int(order_result.get("order") or order_result.get("deal") or 0)
            position_ticket = self._opened_position_ticket(symbol_settings.symbol, side, entry_price, request_volume)
            deal_ticket = position_ticket or order_ticket
            broker_entry_price = entry_price
            actual_levels = levels
            if position_ticket > 0:
                for position in self.client.get_positions(symbol=symbol_settings.symbol, magic=INTERNAL_ORDER_MAGIC):
                    if int(position.get("ticket") or 0) != position_ticket:
                        continue
                    broker_entry_price = float(position.get("price_open") or entry_price)
                    actual_levels = build_strategy_levels(
                        side,
                        broker_entry_price,
                        symbol_settings.buy_win,
                        symbol_settings.buy_lose,
                    )
                    current_tp = float(position.get("tp", 0.0) or 0.0)
                    if abs(current_tp - actual_levels.tp_price) > max(point_size, 1e-9):
                        self.client.modify_position_targets(symbol_settings.symbol, position_ticket, actual_levels.tp_price)
                    break
            if deal_ticket > 0:
                deals[deal_ticket] = ManagedDeal(
                    ticket=deal_ticket,
                    symbol=symbol_settings.symbol,
                    side=side,
                    row_number=int(snapshot["new_row"]["1st"]),
                    row_time=pd.Timestamp(snapshot["new_row"]["open_time"]).isoformat(),
                    signal_price=signal_price,
                    broker_entry_price=broker_entry_price,
                    tp_price=actual_levels.tp_price,
                    entered_by_app=True,
                    opened_at=self._utcnow_iso(),
                )
                self.storage.save_deals(deals)
            runtime.last_executed_row_number = int(snapshot["new_row"]["1st"])
            runtime.last_executed_row_time = pd.Timestamp(snapshot["new_row"]["open_time"]).isoformat()
            runtime.last_executed_side = side
            sizing = order_result.get("sizing") or {}
            if sizing:
                self._save_single_sizing_backup(symbol_settings, side, sizing, broker_entry_price, actual_levels.tp_price)
            target_text = ""
            if sizing:
                expected_profit = float(sizing.get("expected_profit") or 0.0)
                currency = str(sizing.get("account_currency") or "").strip()
                currency_suffix = f" {currency}" if currency else ""
                target_text = f" targeting about {expected_profit:.2f}{currency_suffix}"
            source_text = " using backup size" if str(sizing.get("sizing_source") or "") == "saved_backup" else ""
            return {
                "ok": True,
                "message": f"Opened {side} on {symbol_settings.symbol} with {request_volume:g} volume{source_text}{target_text}.",
                "order_result": order_result,
                "signal_price": signal_price,
                "entry_price": broker_entry_price,
                "tp_price": actual_levels.tp_price,
                "volume": request_volume,
                "sizing": sizing,
            }

        failure_message = str(order_result.get("message") or order_result.get("comment") or "MT5 rejected the order.").strip()
        failure_prefix = "Order was not opened" if order_result.get("stage") == "target_profit_sizing" else "MT5 rejected the order"
        return {
            "ok": False,
            "message": f"{failure_prefix}: {failure_message}",
            "order_result": order_result,
        }

    def _connect_if_needed(self, mirror: MirrorSettings) -> dict[str, Any]:
        signature = (
            mirror.terminal_path.strip(),
            mirror.login.strip(),
            mirror.password,
            mirror.server.strip(),
            bool(mirror.portable),
        )
        if self._connection_signature != signature:
            self.client.shutdown()
            self._connection_signature = signature
        return self.client.connect(self._credentials(mirror))

    def _credentials(self, mirror: MirrorSettings) -> MT5Credentials:
        return MT5Credentials(
            terminal_path=mirror.terminal_path,
            login=mirror.login,
            password=mirror.password,
            server=mirror.server,
            portable=mirror.portable,
        )

    def _market_from_dataset(self, dataset: pd.DataFrame) -> pd.DataFrame:
        market = dataset[["open_time", "open", "high", "low", "close"]].copy()
        market["open_time"] = pd.to_datetime(market["open_time"], errors="coerce")
        return market.dropna(subset=["open_time"]).sort_values("open_time").reset_index(drop=True)

    def _update_runtime_overview(self, runtime: SymbolRuntimeState, dataset: pd.DataFrame, history_length: int) -> None:
        overview = dataset_overview(dataset, history_length)
        runtime.rows = int(overview["rows"])
        runtime.last_history = str(overview["last_pack"] or "")
        runtime.last_pattern = str(overview["last_pattern"] or "")
        runtime.last_bs = str(overview["last_bs"] or "")

        last_bs_time = pd.to_datetime(overview["last_bs_time"], errors="coerce")
        runtime.last_bs_time = "" if pd.isna(last_bs_time) else pd.Timestamp(last_bs_time).isoformat()

        last_time = pd.to_datetime(overview["last_time"], errors="coerce")
        runtime.last_closed_bar_time = "" if pd.isna(last_time) else pd.Timestamp(last_time).isoformat()

        profit_lost = pd.to_numeric(pd.Series([overview["profit_lost"]]), errors="coerce").iloc[0]
        runtime.profit_lost = None if pd.isna(profit_lost) else float(profit_lost)

        max_drop = pd.to_numeric(pd.Series([overview["min_drop"]]), errors="coerce").iloc[0]
        runtime.max_drop = None if pd.isna(max_drop) else float(max_drop)

        max_risk = pd.to_numeric(pd.Series([overview["min_risk"]]), errors="coerce").iloc[0]
        runtime.max_risk = None if pd.isna(max_risk) else float(max_risk)

        runtime.ttl_win = int(overview["count_win"])
        runtime.ttl_lose = int(overview["count_lose"])
        runtime.open_count = int(overview["count_open"])
        tail_columns = ["1st", "open_time", "open", "high", "low", "close", "Pattern", "B/S"]
        available_tail_columns = [column for column in tail_columns if column in dataset.columns]
        recent_frame = dataset.tail(6)[available_tail_columns].copy()
        if "open_time" in recent_frame.columns:
            recent_frame["open_time"] = pd.to_datetime(recent_frame["open_time"], errors="coerce").map(
                lambda value: "" if pd.isna(value) else pd.Timestamp(value).isoformat()
            )
        for column in ["1st"]:
            if column in recent_frame.columns:
                recent_frame[column] = pd.to_numeric(recent_frame[column], errors="coerce").map(
                    lambda value: None if pd.isna(value) else int(value)
                )
        for column in ["open", "high", "low", "close"]:
            if column in recent_frame.columns:
                recent_frame[column] = pd.to_numeric(recent_frame[column], errors="coerce").map(
                    lambda value: None if pd.isna(value) else float(value)
                )
        for column in ["Pattern", "B/S"]:
            if column in recent_frame.columns:
                recent_frame[column] = recent_frame[column].map(lambda value: "" if value is None or pd.isna(value) else str(value))
        runtime.recent_rows = recent_frame.to_dict(orient="records")

    def _timeframe_delta(self, timeframe: str) -> pd.Timedelta:
        mapping = {
            "M1": pd.Timedelta(minutes=1),
            "M5": pd.Timedelta(minutes=5),
            "M15": pd.Timedelta(minutes=15),
            "M30": pd.Timedelta(minutes=30),
            "H1": pd.Timedelta(hours=1),
            "H4": pd.Timedelta(hours=4),
            "D1": pd.Timedelta(days=1),
        }
        return mapping[str(timeframe).strip().upper()]

    def _mode_prefix(self, mode: str) -> str:
        if mode == "live":
            return "Live cycle applied to 1 synced bar. Win/loss analytics skipped."
        if mode == "catch-up":
            return "Catch-up applied to missed bars. Win/loss analytics skipped."
        return "Rebuild applied to missed bars. Win/loss analytics skipped."

    def _cooldown_status(self, runtime: SymbolRuntimeState, snapshot: dict[str, Any]) -> dict[str, Any] | None:
        current_row = int(snapshot["new_row"]["1st"])
        last_row = int(runtime.last_executed_row_number or 0)
        if last_row <= 0:
            return None
        bars_since_last = current_row - last_row
        if bars_since_last > self.ORDER_COOLDOWN_BARS:
            return None
        wait_bars = self.ORDER_COOLDOWN_BARS - bars_since_last + 1
        last_side = runtime.last_executed_side or "-"
        last_time = runtime.last_executed_row_time or "-"
        return {
            "ok": True,
            "skipped": True,
            "message": (
                f"Skipped {snapshot['decision']} on {snapshot['new_row']['1st']}: "
                f"6-bar pause active after {last_side} at {last_time}. Wait {wait_bars} more bar(s)."
            ),
        }

    def _position_side(self, position: dict[str, Any]) -> str:
        return "BUY" if int(position.get("type", 0)) == 0 else "SELL"

    def _matching_deal_ticket(
        self,
        deals: dict[int, ManagedDeal],
        position: dict[str, Any],
        symbol: str,
        side: str,
    ) -> int | None:
        position_price = float(position.get("price_open") or 0.0)
        position_time = self._position_time(position)
        candidates: list[tuple[float, float, int]] = []
        for ticket, deal in deals.items():
            if deal.symbol != symbol or deal.side.strip().upper() != side:
                continue
            deal_price = float(deal.broker_entry_price or deal.signal_price or 0.0)
            price_gap = abs(deal_price - position_price)
            if position_price > 0.0 and price_gap > max(position_price * 0.01, 1e-9):
                continue
            deal_time = pd.to_datetime(deal.opened_at or deal.row_time, errors="coerce")
            if position_time is not None and not pd.isna(deal_time):
                time_gap = abs((pd.Timestamp(position_time) - pd.Timestamp(deal_time)).total_seconds())
            else:
                time_gap = float("inf")
            candidates.append((price_gap, time_gap, ticket))
        if not candidates:
            return None
        candidates.sort(key=lambda item: (item[0], item[1]))
        return candidates[0][2]

    def _opened_position_ticket(self, symbol: str, side: str, entry_price: float, volume: float) -> int:
        positions = self.client.get_positions(symbol=symbol, magic=INTERNAL_ORDER_MAGIC)
        candidates: list[tuple[float, float, int]] = []
        for position in positions:
            if self._position_side(position) != side:
                continue
            position_volume = float(position.get("volume") or 0.0)
            volume_gap = abs(position_volume - float(volume or 0.0))
            price_gap = abs(float(position.get("price_open") or 0.0) - float(entry_price))
            candidates.append((volume_gap, price_gap, int(position["ticket"])))
        if not candidates:
            return 0
        candidates.sort(key=lambda item: (item[0], item[1]))
        return candidates[0][2]

    def _position_time(self, position: dict[str, Any]) -> datetime | None:
        raw_time = position.get("time")
        if raw_time in (None, ""):
            return None
        return datetime.fromtimestamp(int(raw_time), tz=timezone.utc).replace(tzinfo=None)

    def _utcnow_iso(self) -> str:
        return datetime.now(timezone.utc).isoformat()

    def _mark_worker_state(self, worker_state: WorkerState, phase: str, active_symbol: str = "") -> None:
        now = self._utcnow_iso()
        current_pid = int(os.getpid())
        if not worker_state.started_at or int(worker_state.pid or 0) != current_pid:
            worker_state.started_at = now
        worker_state.pid = current_pid
        worker_state.phase = str(phase or "idle")
        worker_state.active_symbol = str(active_symbol or "")
        worker_state.heartbeat_at = now
        worker_state.updated_at = now

    def _touch_worker_heartbeat(self, phase: str | None = None, active_symbol: str | None = None) -> None:
        worker_state = self.storage.load_worker_state()
        self._mark_worker_state(
            worker_state,
            phase=phase or worker_state.phase or "idle",
            active_symbol=worker_state.active_symbol if active_symbol is None else active_symbol,
        )
        self.storage.save_worker_state(worker_state)

    def _heartbeat_progress_callback(self, active_symbol: str, min_interval_seconds: float = 5.0, phase: str = "refresh_symbol"):
        last_touch = 0.0

        def progress() -> None:
            nonlocal last_touch
            now = time.monotonic()
            if now - last_touch < min_interval_seconds:
                return
            last_touch = now
            self._touch_worker_heartbeat(phase, active_symbol)

        return progress

    def _handle_worker_exception(self, exc: Exception) -> None:
        message = f"{type(exc).__name__}: {exc}"
        stack = traceback.format_exc()
        worker_state = self.storage.load_worker_state()
        self._mark_worker_state(worker_state, phase="error", active_symbol=worker_state.active_symbol)
        worker_state.connection_ok = False
        worker_state.connection_message = f"Worker error: {message}"
        worker_state.last_exception_message = message
        self.storage.save_worker_state(worker_state)
        self.storage.log_event(
            "worker_exception",
            {
                "message": message,
                "phase": worker_state.phase,
                "active_symbol": worker_state.active_symbol,
                "traceback": stack,
            },
        )
        self.client.shutdown()
        self._connection_signature = None
