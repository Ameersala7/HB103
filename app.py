from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from hb102.bs_rules import (
    BS_RULE_MODE_OPTIONS,
    BS_RULE_MODE_ULTIMATE_CRYPTO_LOW_VOL,
    BS_RULE_MODE_ULTIMATE_FOREX_ALL_LOW_VOL,
    BS_RULE_MODE_ULTIMATE_ROBUST_BALANCED_LOW_VOL,
    normalize_bs_rule_mode,
)
from hb102.constants import (
    DEFAULT_TARGET_HEADERS,
)
from hb102.engine import build_full_get_dataset, dataset_overview
from hb102.models import AppSettings
from hb102.mt5_client import portable_mode_disabled_reason
from hb102.storage import AppStorage


ROOT = Path(__file__).resolve().parent
APP_NAME = "HB103"
storage = AppStorage(ROOT)

st.set_page_config(page_title=APP_NAME, layout="wide", initial_sidebar_state="expanded")


def format_dt(value: Any) -> str:
    timestamp = pd.to_datetime(value, errors="coerce")
    if pd.isna(timestamp):
        return ""
    return timestamp.strftime("%Y-%m-%d %H:%M:%S")


def format_price(value: Any) -> str:
    numeric = pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0]
    if pd.isna(numeric):
        return ""
    return f"{float(numeric):.5f}"


def format_pct(value: Any) -> str:
    numeric = pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0]
    if pd.isna(numeric):
        return ""
    return f"{float(numeric):.2%}"


def timeframe_delta(timeframe: str) -> pd.Timedelta:
    mapping = {
        "M1": pd.Timedelta(minutes=1),
        "M5": pd.Timedelta(minutes=5),
        "M15": pd.Timedelta(minutes=15),
        "M30": pd.Timedelta(minutes=30),
        "H1": pd.Timedelta(hours=1),
        "H4": pd.Timedelta(hours=4),
        "D1": pd.Timedelta(days=1),
    }
    return mapping.get((timeframe or "").strip().upper(), pd.Timedelta(minutes=15))


def format_bar_close_time(value: Any, timeframe: str) -> str:
    timestamp = pd.to_datetime(value, errors="coerce")
    if pd.isna(timestamp):
        return ""
    return format_dt(timestamp + timeframe_delta(timeframe))


def set_dashboard_reload_timer(target_at: pd.Timestamp | None) -> None:
    if target_at is None:
        timer_script = """
        <script>
        (() => {
          const parentWindow = window.parent;
          if (parentWindow.__hb102DashboardReloadTimer) {
            parentWindow.clearTimeout(parentWindow.__hb102DashboardReloadTimer);
          }
          parentWindow.__hb102DashboardReloadTimer = null;
          parentWindow.__hb102DashboardReloadKey = null;
        })();
        </script>
        """
        components.html(timer_script, height=0)
        return

    parsed_target = pd.to_datetime(target_at, errors="coerce")
    if pd.isna(parsed_target):
        set_dashboard_reload_timer(None)
        return

    now = pd.Timestamp.now()
    delay_ms = max(1000, int((parsed_target - now).total_seconds() * 1000))
    target_key = parsed_target.isoformat()
    timer_script = f"""
    <script>
    (() => {{
      const parentWindow = window.parent;
      const reloadKey = {json.dumps(target_key)};
      const delayMs = {delay_ms};
      if (parentWindow.__hb102DashboardReloadTimer) {{
        parentWindow.clearTimeout(parentWindow.__hb102DashboardReloadTimer);
      }}
      parentWindow.__hb102DashboardReloadKey = reloadKey;
      parentWindow.__hb102DashboardReloadTimer = parentWindow.setTimeout(() => {{
        if (parentWindow.__hb102DashboardReloadKey === reloadKey) {{
          parentWindow.location.reload();
        }}
      }}, delayMs);
    }})();
    </script>
    """
    components.html(timer_script, height=0)


def parse_refresh_token(token: str) -> tuple[str, int, int | None] | None:
    raw = (token or "").strip().lower()
    if not raw or ":" not in raw:
        return None
    left, right = raw.split(":", 1)
    if not right.isdigit():
        return None
    minute = int(right)
    if minute < 0 or minute > 59:
        return None
    if left == "xx":
        return ("hourly", minute, None)
    if not left.isdigit():
        return None
    hour = int(left)
    if hour < 0 or hour > 23:
        return None
    return ("daily", hour, minute)


def next_dashboard_refresh_delay(settings: AppSettings) -> int | None:
    mode = str(getattr(settings.mirror, "dashboard_refresh_mode", "times") or "times").strip().lower()
    if mode == "seconds":
        seconds = max(1, int(getattr(settings.mirror, "dashboard_refresh_seconds", 60) or 60))
        return seconds

    schedule_text = str(getattr(settings.mirror, "dashboard_refresh_times", "") or "")
    now = pd.Timestamp.now().ceil("s")
    delays: list[int] = []
    for item in schedule_text.split(","):
        parsed = parse_refresh_token(item)
        if not parsed:
            continue
        kind, primary, secondary = parsed
        if kind == "hourly":
            candidate = now.floor("h").replace(minute=primary, second=0, microsecond=0, nanosecond=0)
            if candidate <= now:
                candidate += pd.Timedelta(hours=1)
        else:
            candidate = now.floor("d").replace(hour=primary, minute=int(secondary or 0), second=0, microsecond=0, nanosecond=0)
            if candidate <= now:
                candidate += pd.Timedelta(days=1)
        delays.append(max(1, int((candidate - now).total_seconds())))
    if delays:
        return min(delays)

    return 60


def load_state() -> tuple[AppSettings, Any]:
    settings = storage.load_settings()
    storage.set_active_settings(settings)
    return settings, storage.load_worker_state()


def persist_settings(settings: AppSettings) -> None:
    storage.save_settings(settings)


def format_age(seconds: int | float | None) -> str:
    if seconds is None:
        return ""
    total = max(0, int(seconds))
    hours, remainder = divmod(total, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours:
        return f"{hours}h {minutes}m {secs}s"
    if minutes:
        return f"{minutes}m {secs}s"
    return f"{secs}s"


def worker_health_snapshot(settings: AppSettings, worker_state: Any) -> dict[str, Any]:
    heartbeat = pd.to_datetime(
        getattr(worker_state, "heartbeat_at", "") or getattr(worker_state, "updated_at", ""),
        utc=True,
        errors="coerce",
    )
    enabled_count = max(
        1,
        sum(1 for symbol in settings.watchlist if settings.symbols.get(symbol) and settings.symbols[symbol].enabled),
    )
    stale_after_seconds = max(1800, enabled_count * 120)
    now = pd.Timestamp.now(tz="UTC")

    if pd.isna(heartbeat):
        return {
            "status": "unknown",
            "heartbeat_text": "-",
            "age_text": "",
            "phase": getattr(worker_state, "phase", "") or "idle",
            "active_symbol": getattr(worker_state, "active_symbol", "") or "",
            "stale_after_seconds": stale_after_seconds,
            "message": "Worker heartbeat unavailable.",
            "exception": getattr(worker_state, "last_exception_message", "") or "",
            "pid": int(getattr(worker_state, "pid", 0) or 0),
        }

    age_seconds = float((now - heartbeat).total_seconds())
    status = "stale" if age_seconds > stale_after_seconds else "ok"
    if (
        getattr(worker_state, "phase", "") == "error"
        or getattr(worker_state, "last_exception_message", "")
        or not bool(getattr(worker_state, "connection_ok", False))
    ):
        status = "error"

    return {
        "status": status,
        "heartbeat_text": format_dt(heartbeat),
        "age_text": format_age(age_seconds),
        "phase": getattr(worker_state, "phase", "") or "idle",
        "active_symbol": getattr(worker_state, "active_symbol", "") or "",
        "stale_after_seconds": stale_after_seconds,
        "message": getattr(worker_state, "connection_message", "") or "",
        "exception": getattr(worker_state, "last_exception_message", "") or "",
        "pid": int(getattr(worker_state, "pid", 0) or 0),
    }


def worker_cycle_complete(worker_state: Any) -> bool:
    phase = (getattr(worker_state, "phase", "") or "idle").strip().lower()
    if phase == "error":
        return False
    if phase in {"planning", "bootstrap_symbol", "refresh_symbol"}:
        return False
    started = pd.to_datetime(getattr(worker_state, "last_cycle_started_at", ""), utc=True, errors="coerce")
    completed = pd.to_datetime(getattr(worker_state, "last_cycle_completed_at", ""), utc=True, errors="coerce")
    if not pd.isna(started) and not pd.isna(completed) and completed >= started:
        return True
    if phase in {"polling", "connected", "monitor_positions"}:
        return not pd.isna(completed)
    if pd.isna(started):
        return phase == "idle"
    return not pd.isna(completed) and completed >= started


def refresh_order_matches_rule_modes(payload: dict[str, Any], settings: AppSettings, symbol_map: dict[str, str]) -> bool:
    matched_symbols = 0
    for raw_item in list(payload.get("symbols") or []):
        item = raw_item if isinstance(raw_item, dict) else {}
        symbol_key = str(item.get("symbol") or "").strip().upper()
        canonical_symbol = symbol_map.get(symbol_key)
        if not canonical_symbol:
            continue
        symbol_settings = settings.symbols.get(canonical_symbol)
        if not symbol_settings:
            continue
        matched_symbols += 1
        event_rule_mode = str(item.get("bs_rule_mode") or "").strip()
        current_rule_mode = str(symbol_settings.bs_rule_mode or "").strip()
        if not event_rule_mode or normalize_bs_rule_mode(event_rule_mode) != normalize_bs_rule_mode(current_rule_mode):
            return False
    return matched_symbols > 0


def dashboard_symbol_order(settings: AppSettings) -> list[str]:
    watchlist = list(settings.watchlist)
    if not watchlist:
        return []

    symbol_map = {str(symbol).upper(): str(symbol) for symbol in watchlist}
    events = storage.list_recent_events(limit=max(200, len(watchlist) * 20))

    for event in reversed(events):
        if str(event.get("event") or "") != "refresh_order":
            continue
        payload = dict(event.get("payload") or {})
        if not refresh_order_matches_rule_modes(payload, settings, symbol_map):
            continue
        ordered: list[str] = []
        seen: set[str] = set()
        for item in list(payload.get("symbols") or []):
            item_payload = item if isinstance(item, dict) else {}
            symbol_key = str(item_payload.get("symbol") or "").strip().upper()
            canonical_symbol = symbol_map.get(symbol_key)
            if not canonical_symbol or canonical_symbol in seen:
                continue
            ordered.append(canonical_symbol)
            seen.add(canonical_symbol)
        if ordered:
            enabled_missing = [
                symbol
                for symbol in watchlist
                if symbol not in seen and settings.symbols.get(symbol) and settings.symbols[symbol].enabled
            ]
            disabled_missing = [symbol for symbol in watchlist if symbol not in seen and symbol not in enabled_missing]
            ordered.extend(enabled_missing)
            ordered.extend(disabled_missing)
            return ordered

    enabled_symbols = [symbol for symbol in watchlist if settings.symbols.get(symbol) and settings.symbols[symbol].enabled]
    disabled_symbols = [symbol for symbol in watchlist if symbol not in enabled_symbols]
    return [*enabled_symbols, *disabled_symbols]


def rebuild_symbol_from_saved_history(settings: AppSettings, symbol: str, runtime_message: str | None = None) -> tuple[bool, str]:
    symbol_settings = settings.symbols[symbol]
    dataset = storage.load_symbol_data(symbol_settings.symbol, symbol_settings.timeframe)
    if dataset.empty:
        return False, f"No saved history exists for `{symbol}` yet. The worker will build it on the next cycle."

    market_columns = ["open_time", "open", "high", "low", "close"]
    market_df = dataset[market_columns].copy()
    market_df["open_time"] = pd.to_datetime(market_df["open_time"], errors="coerce")
    for column in ["open", "high", "low", "close"]:
        market_df[column] = pd.to_numeric(market_df[column], errors="coerce")
    market_df = market_df.dropna(subset=market_columns).drop_duplicates(subset=["open_time"], keep="last").sort_values("open_time").reset_index(drop=True)

    if market_df.empty:
        return False, f"Saved history for `{symbol}` does not contain valid market bars."

    rebuilt, _ = build_full_get_dataset(
        market_df,
        history_length=symbol_settings.history_length,
        default_side=symbol_settings.default_side,
        buy_win=symbol_settings.buy_win,
        buy_lose=symbol_settings.buy_lose,
        target_df=symbol_settings.target_frame(),
        bs_rule_mode=symbol_settings.bs_rule_mode,
    )
    storage.save_symbol_data(symbol_settings.symbol, rebuilt, symbol_settings.timeframe)
    worker_state = storage.load_worker_state()
    runtime = worker_state.ensure_symbol(symbol_settings.symbol)
    runtime.worker_message = runtime_message or "Rebuilt full history and win/loss analytics."
    runtime.updated_at = pd.Timestamp.now(tz="UTC").isoformat()
    overview = dataset_overview(rebuilt, symbol_settings.history_length)
    runtime.rows = int(overview["rows"])
    runtime.last_history = str(overview["last_pack"] or "")
    runtime.last_pattern = str(overview["last_pattern"] or "")
    runtime.last_bs = str(overview["last_bs"] or "")
    runtime.last_bs_time = "" if pd.isna(pd.to_datetime(overview["last_bs_time"], errors="coerce")) else pd.Timestamp(overview["last_bs_time"]).isoformat()
    runtime.last_closed_bar_time = "" if pd.isna(pd.to_datetime(overview["last_time"], errors="coerce")) else pd.Timestamp(overview["last_time"]).isoformat()
    runtime.profit_lost = None if pd.isna(pd.to_numeric(pd.Series([overview["profit_lost"]]), errors="coerce").iloc[0]) else float(pd.to_numeric(pd.Series([overview["profit_lost"]]), errors="coerce").iloc[0])
    runtime.ttl_win = int(overview["count_win"])
    runtime.ttl_lose = int(overview["count_lose"])
    runtime.open_count = int(overview["count_open"])
    runtime.max_drop = None if pd.isna(pd.to_numeric(pd.Series([overview["min_drop"]]), errors="coerce").iloc[0]) else float(pd.to_numeric(pd.Series([overview["min_drop"]]), errors="coerce").iloc[0])
    runtime.max_risk = None if pd.isna(pd.to_numeric(pd.Series([overview["min_risk"]]), errors="coerce").iloc[0]) else float(pd.to_numeric(pd.Series([overview["min_risk"]]), errors="coerce").iloc[0])
    worker_state.updated_at = pd.Timestamp.now(tz="UTC").isoformat()
    storage.save_worker_state(worker_state)
    storage.log_event("rebuild_symbol_history", {"symbol": symbol_settings.symbol, "rows": int(len(rebuilt))})
    return True, f"Rebuilt `{symbol}` over {len(rebuilt)} saved bars."


def rebuild_all_symbols_from_saved_history(settings: AppSettings, progress_slot: Any | None = None) -> tuple[int, int, list[str]]:
    symbols = [symbol for symbol in settings.watchlist if symbol in settings.symbols]
    total = len(symbols)
    rebuilt_count = 0
    skipped_count = 0
    messages: list[str] = []

    if not symbols:
        return 0, 0, ["No symbols configured."]

    for index, symbol in enumerate(symbols, start=1):
        if progress_slot is not None:
            progress_slot.progress((index - 1) / total)
        ok, message = rebuild_symbol_from_saved_history(
            settings,
            symbol,
            runtime_message="Rebuilt win/loss analytics from dashboard all-symbol run.",
        )
        if ok:
            rebuilt_count += 1
        else:
            skipped_count += 1
        messages.append(message)

    if progress_slot is not None:
        progress_slot.progress(1.0)

    storage.log_event(
        "rebuild_all_symbol_history",
        {
            "symbols": total,
            "rebuilt": rebuilt_count,
            "skipped": skipped_count,
        },
    )
    return rebuilt_count, skipped_count, messages


def overview_from_runtime(runtime: Any | None) -> dict[str, Any] | None:
    if runtime is None:
        return None
    if not (
        runtime.rows
        or runtime.last_history
        or runtime.last_pattern
        or runtime.last_bs
        or runtime.last_closed_bar_time
    ):
        return None
    return {
        "rows": int(runtime.rows),
        "last_pack": runtime.last_history,
        "last_time": runtime.last_closed_bar_time,
        "last_pattern": runtime.last_pattern,
        "last_bs": runtime.last_bs,
        "last_bs_time": runtime.last_bs_time,
        "min_drop": runtime.max_drop,
        "min_risk": runtime.max_risk,
        "profit_lost": runtime.profit_lost,
        "count_win": int(runtime.ttl_win),
        "count_lose": int(runtime.ttl_lose),
        "count_open": int(runtime.open_count),
    }


def apply_symbol_form_values(
    settings: AppSettings,
    symbol: str,
    *,
    enabled: bool,
    target_profit: float,
    history_length: int,
    default_side: str,
    bs_rule_mode: str,
    buy_win: float,
    buy_lose: float,
    target_frame: Any,
) -> None:
    symbol_settings = settings.symbols[symbol]
    symbol_settings.enabled = bool(enabled)
    symbol_settings.target_profit = float(target_profit)
    symbol_settings.history_length = int(history_length)
    symbol_settings.default_side = default_side
    symbol_settings.bs_rule_mode = normalize_bs_rule_mode(bs_rule_mode)
    symbol_settings.buy_win = float(buy_win)
    symbol_settings.buy_lose = float(buy_lose)
    clean_frame = pd.DataFrame(target_frame)
    for header in DEFAULT_TARGET_HEADERS:
        if header not in clean_frame.columns:
            clean_frame[header] = ""
    symbol_settings.target_rules = clean_frame[DEFAULT_TARGET_HEADERS].fillna("").astype(str).to_dict(orient="records")
    persist_settings(settings)


def render_mirror_settings(settings: AppSettings, worker_state: Any) -> None:
    st.subheader("Mirror Settings")
    st.caption(worker_state.connection_message or "Worker status unavailable.")
    current_broker_data = storage.default_broker_data_profile(settings)
    current_paths = storage.broker_data_paths(settings)
    st.caption(f"Active broker data: `{current_broker_data}` | Symbols: `{current_paths['symbol_dir']}`")
    current_portable_warning = portable_mode_disabled_reason(settings.mirror.terminal_path) if settings.mirror.portable else ""
    if current_portable_warning:
        st.warning(current_portable_warning)

    with st.form("mirror_settings_form"):
        col1, col2, col3 = st.columns(3)
        terminal_path = col1.text_input("MT5 Terminal Path", value=settings.mirror.terminal_path)
        login = col2.text_input("Login", value=settings.mirror.login)
        server = col3.text_input("Server", value=settings.mirror.server)

        col4, col5, col6 = st.columns(3)
        password = col4.text_input("Password", value=settings.mirror.password, type="password")
        portable = col5.checkbox("Portable", value=settings.mirror.portable)
        allow_live_trading = col6.checkbox("Allow Live Trading", value=settings.mirror.allow_live_trading)

        col7, col8 = st.columns(2)
        auto_execute = col7.checkbox("Auto Execute", value=settings.mirror.auto_execute)
        worker_poll_seconds = col8.number_input("Worker Poll Seconds", min_value=1, value=int(settings.mirror.worker_poll_seconds), step=1)

        server_profile = f"{server.strip()} data" if server.strip() else storage.DEFAULT_BROKER_DATA_PROFILE
        broker_data_options = storage.list_broker_data_profiles(settings)
        for option in [current_broker_data, server_profile]:
            if option and option not in broker_data_options:
                broker_data_options.insert(0, option)
        broker_data_options = sorted(dict.fromkeys(broker_data_options), key=str.lower)
        broker_data_index = broker_data_options.index(current_broker_data) if current_broker_data in broker_data_options else 0
        profile_col1, profile_col2 = st.columns([2, 2])
        broker_data_choice = profile_col1.selectbox(
            "Broker Data",
            broker_data_options,
            index=broker_data_index,
            help="Each broker data profile has separate symbol history, worker state, deals, positions, and events.",
        )
        broker_data_custom = profile_col2.text_input(
            "New Broker Data Name",
            value="",
            placeholder=server_profile,
            help="Type a name such as XBTFX-MetaTrader5 data or PepperstoneUK-Demo data. Leave empty to use the selected profile.",
        )

        comment = st.text_input("Comment", value=settings.mirror.comment)

        submitted = st.form_submit_button("Save Mirror Settings", type="primary")

    if submitted:
        selected_broker_data = broker_data_custom.strip() or str(broker_data_choice or "").strip() or server_profile
        portable_warning = portable_mode_disabled_reason(terminal_path) if portable else ""
        if portable_warning:
            portable = False
        settings.mirror.terminal_path = terminal_path.strip()
        settings.mirror.login = login.strip()
        settings.mirror.server = server.strip()
        settings.mirror.broker_data_profile = storage.normalize_broker_data_profile(selected_broker_data)
        settings.mirror.password = password
        settings.mirror.portable = portable
        settings.mirror.allow_live_trading = allow_live_trading
        settings.mirror.auto_execute = auto_execute
        settings.mirror.worker_poll_seconds = int(worker_poll_seconds)
        settings.mirror.comment = comment.strip() or APP_NAME
        persist_settings(settings)
        if portable_warning:
            st.warning(f"{portable_warning} Saved with Portable off.")
        st.success(f"Mirror settings saved. Active broker data: `{settings.mirror.broker_data_profile}`.")
        st.rerun()


def render_symbol_settings(settings: AppSettings) -> None:
    st.subheader("Symbols")
    rebuild_notice = st.session_state.pop("symbol_rebuild_notice", "")
    rebuild_details = st.session_state.pop("symbol_rebuild_details", [])
    if rebuild_notice:
        st.success(rebuild_notice)
    if rebuild_details:
        with st.expander("All-symbol recalculation details", expanded=False):
            for message in rebuild_details:
                st.write(message)

    with st.form("add_symbol_form"):
        new_symbol = st.text_input("Add Symbol", value="", placeholder="BTCUSD")
        add_symbol = st.form_submit_button("Add Symbol")
    if add_symbol and new_symbol.strip():
        settings.ensure_symbol(new_symbol)
        persist_settings(settings)
        st.success(f"Added `{new_symbol.strip().upper()}`.")
        st.rerun()

    if not settings.watchlist:
        st.info("Add at least one symbol.")
        return

    symbol = st.selectbox("Watchlist Symbol", settings.watchlist, index=settings.watchlist.index(settings.selected_symbol or settings.watchlist[0]))
    settings.selected_symbol = symbol
    symbol_settings = settings.symbols[symbol]

    col_a, col_b = st.columns([1, 3])
    if col_a.button("Remove Symbol", type="secondary"):
        settings.remove_symbol(symbol)
        persist_settings(settings)
        st.rerun()
    col_b.caption("The worker process uses only enabled symbols.")

    worker_state = storage.load_worker_state()
    health = worker_health_snapshot(settings, worker_state)
    cycle_refresh_running = health["phase"] in {"planning", "bootstrap_symbol", "refresh_symbol"}
    symbol_dataset = pd.DataFrame()
    if not cycle_refresh_running:
        symbol_dataset = storage.load_symbol_data(symbol_settings.symbol, symbol_settings.timeframe, safe_copy=True)
    overview = dataset_overview(symbol_dataset, symbol_settings.history_length) if not symbol_dataset.empty else overview_from_runtime(
        worker_state.symbols.get(symbol)
    )
    if overview is None:
        overview = dataset_overview(pd.DataFrame(), symbol_settings.history_length)

    metric_cols = st.columns(8)
    metric_cols[0].metric("Last History", overview["last_pack"] or "-")
    metric_cols[1].metric("Max Drop", format_pct(overview["min_drop"]) or "-")
    metric_cols[2].metric("Max Risk", format_pct(overview["min_risk"]) or "-")
    metric_cols[3].metric("Profit & Lost", format_pct(overview["profit_lost"]) or "-")
    metric_cols[4].metric("Ttl Win", int(overview["count_win"]))
    metric_cols[5].metric("Ttl Lose", int(overview["count_lose"]))
    metric_cols[6].metric("Open", int(overview["count_open"]))
    metric_cols[7].metric("Last B/S", overview["last_bs"] or "-")

    with st.form(f"symbol_settings_form::{symbol}"):
        col1, col2, col3, col4 = st.columns(4)
        enabled = col1.checkbox("Enabled", value=symbol_settings.enabled)
        target_profit = col2.number_input(
            "Target Profit",
            min_value=0.0,
            value=float(symbol_settings.target_profit),
            step=1.0,
            help="Interpreted in your MT5 account currency. Must be above 0 for live entries.",
        )
        history_length = col3.number_input("Max History", min_value=1, value=int(symbol_settings.history_length), step=1)
        default_side = col4.selectbox("Default Side", ["Sell", "Buy"], index=0 if symbol_settings.default_side == "Sell" else 1)

        current_rule_mode = normalize_bs_rule_mode(symbol_settings.bs_rule_mode)
        bs_rule_mode = st.selectbox(
            "B/S Rule Mode",
            BS_RULE_MODE_OPTIONS,
            index=BS_RULE_MODE_OPTIONS.index(current_rule_mode),
            help=(
                f"`{BS_RULE_MODE_ULTIMATE_CRYPTO_LOW_VOL}` keeps the original crypto rule set. "
                f"`{BS_RULE_MODE_ULTIMATE_FOREX_ALL_LOW_VOL}` uses the forex-tested conservative subset. "
                f"`{BS_RULE_MODE_ULTIMATE_ROBUST_BALANCED_LOW_VOL}` uses a stricter train/test robust subset. "
                "All Ultimate modes only allow signals when the 48-bar volatility rank is below 70%."
            ),
        )

        col5, col6 = st.columns(2)
        buy_win = col5.number_input(
            "Win % (entry basis)",
            value=float(symbol_settings.buy_win),
            format="%.6f",
            help="Applied to the signal entry basis for both sides: BUY target is above entry, SELL target is below entry.",
        )
        buy_lose = col6.number_input(
            "Lose % (entry basis)",
            value=float(symbol_settings.buy_lose),
            format="%.6f",
            help="Use a negative value. Applied to the signal entry basis for both sides: BUY loss is below entry, SELL loss is above entry.",
        )

        target_frame = st.data_editor(
            symbol_settings.target_frame(),
            num_rows="dynamic",
            width="stretch",
            key=f"targets::{symbol}",
        )

        button_col1, button_col2, button_col3, _ = st.columns([1, 1.3, 2.1, 4.9])
        with button_col1:
            save_only = st.form_submit_button("Save Settings", type="primary")
        with button_col2:
            save_and_rebuild = st.form_submit_button("Save + Rebuild History", type="secondary")
        with button_col3:
            save_and_rebuild_all = st.form_submit_button(
                "Save + Recalculate all Symbols",
                type="secondary",
                help="Save this symbol's settings, then rebuild W/L, Status, Hook, Drop, and Risk for every configured symbol from saved local bars.",
            )

    if save_only or save_and_rebuild or save_and_rebuild_all:
        apply_symbol_form_values(
            settings,
            symbol,
            enabled=enabled,
            target_profit=target_profit,
            history_length=history_length,
            default_side=default_side,
            bs_rule_mode=bs_rule_mode,
            buy_win=buy_win,
            buy_lose=buy_lose,
            target_frame=target_frame,
        )
        persist_settings(settings)

    if save_only:
        st.success(f"Saved `{symbol}` settings. History was not rebuilt.")

    if save_and_rebuild:
        saved_rows = len(storage.load_symbol_data(symbol_settings.symbol, symbol_settings.timeframe, columns=["open_time"]))
        progress_slot = st.empty()
        progress_slot.info(f"Rebuilding `{symbol}` from {saved_rows} saved bars. This can take a while on large history.")
        with st.spinner(f"Rebuilding `{symbol}` from the start..."):
            ok, message = rebuild_symbol_from_saved_history(
                settings,
                symbol,
                runtime_message="Rebuilt full history after symbol settings change.",
            )
        if ok:
            st.session_state["dashboard_symbol_datasets"] = {}
            st.session_state.pop("dashboard_completed_snapshot", None)
            st.session_state["symbol_rebuild_notice"] = f"Saved `{symbol}` settings. {message}"
            st.rerun()
        else:
            progress_slot.warning(message)

    if save_and_rebuild_all:
        set_dashboard_reload_timer(None)
        status_slot = st.empty()
        progress_slot = st.progress(0.0)
        with st.spinner("Recalculating all symbols from saved history..."):
            rebuilt_count, skipped_count, messages = rebuild_all_symbols_from_saved_history(settings, progress_slot)
        summary = f"Saved `{symbol}` settings. Recalculated {rebuilt_count} symbol(s)."
        if skipped_count:
            summary += f" Skipped {skipped_count} symbol(s) without valid saved bars."
        if rebuilt_count:
            st.session_state["dashboard_symbol_datasets"] = {}
            st.session_state.pop("dashboard_completed_snapshot", None)
            st.session_state["symbol_rebuild_notice"] = summary
            st.session_state["symbol_rebuild_details"] = messages
            st.rerun()
        else:
            status_slot.warning(summary)
            with st.expander("All-symbol recalculation details", expanded=True):
                for message in messages:
                    st.write(message)


def render_dashboard(settings: AppSettings, worker_state: Any) -> None:
    st.subheader("Dashboard")

    current_settings, current_worker_state = load_state()
    health = worker_health_snapshot(current_settings, current_worker_state)
    current_cycle_complete = worker_cycle_complete(current_worker_state)
    cycle_refresh_running = health["phase"] in {"planning", "bootstrap_symbol", "refresh_symbol"}
    if (not cycle_refresh_running) or current_cycle_complete or "dashboard_completed_snapshot" not in st.session_state:
        st.session_state["dashboard_completed_snapshot"] = (current_settings, current_worker_state)
        st.session_state.setdefault("dashboard_symbol_datasets", {})

    live_settings, live_worker_state = st.session_state["dashboard_completed_snapshot"]
    symbol_dataset_cache = st.session_state.setdefault("dashboard_symbol_datasets", {})
    completed_cycle_text = format_dt(getattr(current_worker_state, "last_cycle_completed_at", ""))
    cycle_started_text = format_dt(getattr(current_worker_state, "last_cycle_started_at", ""))
    data_completed_cycle_text = format_dt(getattr(live_worker_state, "last_cycle_completed_at", ""))
    st.caption(
        f"Worker Updated: {completed_cycle_text or format_dt(current_worker_state.updated_at) or '-'} | "
        f"Dashboard data: completed cycle {data_completed_cycle_text or '-'}"
    )
    if cycle_refresh_running and health["status"] not in {"stale", "error"}:
        refresh_target = pd.Timestamp.now().ceil("s") + pd.Timedelta(seconds=5)
        st.session_state["dashboard_refresh_target_at"] = refresh_target.isoformat()
        set_dashboard_reload_timer(refresh_target)
        st.caption("Dashboard auto-refresh: polling every 5s until the current worker cycle finishes.")
    else:
        next_refresh_delay = next_dashboard_refresh_delay(current_settings)
        if next_refresh_delay is not None:
            refresh_target = pd.Timestamp.now().ceil("s") + pd.Timedelta(seconds=int(next_refresh_delay))
            st.session_state["dashboard_refresh_target_at"] = refresh_target.isoformat()
            set_dashboard_reload_timer(refresh_target)
            st.caption(f"Dashboard auto-refresh: next reload in about {format_age(next_refresh_delay)}.")
        else:
            st.session_state.pop("dashboard_refresh_target_at", None)
            set_dashboard_reload_timer(None)
    health_line = (
        f"Worker heartbeat: {health['heartbeat_text'] or '-'}"
        f" ({health['age_text'] or 'unknown age'}) | "
        f"Phase: {health['phase']}"
    )
    if health.get("active_symbol"):
        health_line += f" | Symbol: {health['active_symbol']}"
    if health.get("pid"):
        health_line += f" | PID: {health['pid']}"
    st.caption(health_line)
    if health["status"] == "stale":
        st.error(
            f"Worker looks stale. Last heartbeat was {health['age_text']} ago "
            f"(threshold {format_age(health['stale_after_seconds'])})."
        )
    elif health["status"] == "error":
        st.error(f"Worker error: {health['exception'] or health['message'] or 'Unknown worker error.'}")
    elif health["status"] == "unknown":
        st.warning(health["message"])
    elif health["phase"] in {"planning", "bootstrap_symbol", "refresh_symbol"}:
        active_symbol = health["active_symbol"] or "-"
        cycle_note = f"Current cycle started at {cycle_started_text or '-'}."
        if completed_cycle_text:
            cycle_note += f" Last completed cycle was {completed_cycle_text}."
        if health["phase"] == "bootstrap_symbol":
            st.info(f"Downloading and building full bar history for `{active_symbol}`. {cycle_note}")
        else:
            st.info(
                f"Worker cycle still running on `{active_symbol}`. "
                f"Some symbols can stay one bar behind until the cycle finishes. {cycle_note}"
            )
    elif not current_cycle_complete:
        st.info(
            f"Worker cycle still running in `{health['phase']}`. "
            "Dashboard data will reload automatically after the cycle finishes."
        )

    ordered_symbols = dashboard_symbol_order(live_settings)
    rows: list[dict[str, Any]] = []
    for symbol in ordered_symbols:
        symbol_settings = live_settings.symbols.get(symbol)
        if not symbol_settings:
            continue
        runtime = live_worker_state.symbols.get(symbol)

        if runtime and (
            runtime.rows
            or runtime.last_history
            or runtime.last_pattern
            or runtime.last_bs
            or runtime.last_closed_bar_time
        ):
            overview = {
                "rows": int(runtime.rows),
                "last_pack": runtime.last_history,
                "last_time": runtime.last_closed_bar_time,
                "last_pattern": runtime.last_pattern,
                "last_bs": runtime.last_bs,
                "last_bs_time": runtime.last_bs_time,
                "min_drop": runtime.max_drop,
                "min_risk": runtime.max_risk,
                "profit_lost": runtime.profit_lost,
                "count_win": int(runtime.ttl_win),
                "count_lose": int(runtime.ttl_lose),
                "count_open": int(runtime.open_count),
            }
        else:
            dataset = (
                storage.load_symbol_data(symbol_settings.symbol, symbol_settings.timeframe, safe_copy=True)
                if not cycle_refresh_running
                else pd.DataFrame()
            )
            overview = dataset_overview(dataset, symbol_settings.history_length)
        rows.append(
            {
                "Symbol": symbol,
                "Enabled": symbol_settings.enabled,
                "Rows": overview["rows"],
                "Last History": overview["last_pack"] or "-",
                "Last Closed Bar": format_bar_close_time(overview["last_time"], symbol_settings.timeframe),
                "Last Pattern": overview["last_pattern"] or "-",
                "Last B/S": overview["last_bs"] or "-",
                "Last B/S Bar Open": format_dt(overview["last_bs_time"]),
                "Max Drop": format_pct(overview["min_drop"]) or "-",
                "Max Risk": format_pct(overview["min_risk"]) or "-",
                "Profit & Lost": format_pct(overview["profit_lost"]) or "-",
                "Ttl Win": int(overview["count_win"]),
                "Ttl Lose": int(overview["count_lose"]),
                "Open": int(overview["count_open"]),
                "Signal Price": format_price(None if runtime is None else runtime.last_signal_price),
                "Last Executed": format_dt(None if runtime is None else runtime.last_executed_row_time),
                "Worker Message": "" if runtime is None else runtime.worker_message,
            }
        )

    if rows:
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
    else:
        st.info("No symbols configured.")

    if ordered_symbols:
        default_symbol = live_settings.selected_symbol or ordered_symbols[0]
        if default_symbol not in ordered_symbols:
            default_symbol = ordered_symbols[0]
        if st.session_state.get("dashboard_selected_symbol") not in ordered_symbols:
            st.session_state["dashboard_selected_symbol"] = default_symbol
        symbol = st.selectbox("Inspect Symbol", ordered_symbols, key="dashboard_selected_symbol")
        runtime = live_worker_state.symbols.get(symbol)
        analytics_col, all_analytics_col, _ = st.columns([1.6, 2.4, 5])
        with analytics_col:
            rebuild_analytics = st.button(
                "Recalculate Analytics",
                disabled=cycle_refresh_running,
                help="Rebuilds W/L, Status, Hook, Drop, and Risk for this symbol from saved local bars.",
            )
        with all_analytics_col:
            rebuild_all_analytics = st.button(
                "Recalculate All Symbols Analytics",
                disabled=cycle_refresh_running,
                help="Rebuilds W/L, Status, Hook, Drop, and Risk for every configured symbol that has saved local bars.",
            )
        if rebuild_analytics:
            set_dashboard_reload_timer(None)
            progress_slot = st.empty()
            progress_slot.info(f"Recalculating `{symbol}` analytics from saved bars.")
            with st.spinner(f"Recalculating `{symbol}` analytics..."):
                ok, message = rebuild_symbol_from_saved_history(
                    live_settings,
                    symbol,
                    runtime_message="Rebuilt win/loss analytics from dashboard.",
                )
            if ok:
                progress_slot.success(message)
                st.session_state["dashboard_symbol_datasets"] = {}
                st.session_state.pop("dashboard_completed_snapshot", None)
                st.rerun()
            else:
                progress_slot.warning(message)
        if rebuild_all_analytics:
            set_dashboard_reload_timer(None)
            status_slot = st.empty()
            progress_slot = st.progress(0.0)
            with st.spinner("Recalculating all symbols analytics..."):
                rebuilt_count, skipped_count, messages = rebuild_all_symbols_from_saved_history(live_settings, progress_slot)
            summary = f"Rebuilt analytics for {rebuilt_count} symbol(s)."
            if skipped_count:
                summary += f" Skipped {skipped_count} symbol(s) without valid saved bars."
            if rebuilt_count:
                status_slot.success(summary)
                with st.expander("All-symbol recalculation details", expanded=False):
                    for message in messages:
                        st.write(message)
                st.session_state["dashboard_symbol_datasets"] = {}
                st.session_state.pop("dashboard_completed_snapshot", None)
                st.rerun()
            else:
                status_slot.warning(summary)
                with st.expander("All-symbol recalculation details", expanded=True):
                    for message in messages:
                        st.write(message)
        symbol_settings = live_settings.symbols[symbol]
        cache_key = f"{symbol_settings.symbol}:{symbol_settings.timeframe}"
        if not cycle_refresh_running:
            dataset = storage.load_symbol_data(symbol_settings.symbol, symbol_settings.timeframe, safe_copy=True)
            symbol_dataset_cache[cache_key] = dataset
        else:
            dataset = symbol_dataset_cache.get(cache_key, pd.DataFrame())
        if not dataset.empty:
            overview = dataset_overview(dataset, symbol_settings.history_length)
        elif runtime and (
            runtime.rows
            or runtime.last_history
            or runtime.last_pattern
            or runtime.last_bs
            or runtime.last_closed_bar_time
        ):
            overview = {
                "rows": int(runtime.rows),
                "last_pack": runtime.last_history,
                "last_time": runtime.last_closed_bar_time,
                "last_pattern": runtime.last_pattern,
                "last_bs": runtime.last_bs,
                "last_bs_time": runtime.last_bs_time,
                "min_drop": runtime.max_drop,
                "min_risk": runtime.max_risk,
                "profit_lost": runtime.profit_lost,
                "count_win": int(runtime.ttl_win),
                "count_lose": int(runtime.ttl_lose),
                "count_open": int(runtime.open_count),
            }
        else:
            overview = dataset_overview(dataset, symbol_settings.history_length)
        metric_cols = st.columns(8)
        metric_cols[0].metric("Last History", overview["last_pack"] or "-")
        metric_cols[1].metric("Max Drop", format_pct(overview["min_drop"]) or "-")
        metric_cols[2].metric("Max Risk", format_pct(overview["min_risk"]) or "-")
        metric_cols[3].metric("Profit & Lost", format_pct(overview["profit_lost"]) or "-")
        metric_cols[4].metric("Ttl Win", int(overview["count_win"]))
        metric_cols[5].metric("Ttl Lose", int(overview["count_lose"]))
        metric_cols[6].metric("Open", int(overview["count_open"]))
        metric_cols[7].metric("Last B/S", overview["last_bs"] or "-")
        if not dataset.empty:
            display = dataset.copy()
            if "open_time" in display.columns:
                display = display.sort_values("open_time", ascending=False).reset_index(drop=True)
                close_times = pd.to_datetime(display["open_time"], errors="coerce") + timeframe_delta(
                    live_settings.symbols[symbol].timeframe
                )
                display.insert(2, "bar_close_time", close_times.map(format_dt))
                display["open_time"] = display["open_time"].map(format_dt)
                display = display.rename(columns={"open_time": "Bar Open", "bar_close_time": "Bar Close"})
            st.dataframe(display, width="stretch", hide_index=True)
        elif cycle_refresh_running:
            st.info("Waiting for the worker cycle to finish before loading symbol data.")
        else:
            st.info("No dataset saved for this symbol yet.")


def render_deals() -> None:
    st.subheader("Deals")
    positions = storage.load_positions()
    deals = storage.load_deals()

    if positions:
        frame = pd.DataFrame([item.to_dict() for item in positions])
        if "row_time" in frame.columns:
            frame["row_time"] = frame["row_time"].map(format_dt)
        if "updated_at" in frame.columns:
            frame["updated_at"] = frame["updated_at"].map(format_dt)
        st.markdown("**Broker Positions Managed By Worker**")
        st.dataframe(frame, width="stretch", hide_index=True)
    else:
        st.info("No active managed broker positions.")

    if deals:
        frame = pd.DataFrame([deal.to_dict() for deal in deals.values()])
        if "row_time" in frame.columns:
            frame["row_time"] = frame["row_time"].map(format_dt)
        if "opened_at" in frame.columns:
            frame["opened_at"] = frame["opened_at"].map(format_dt)
        st.markdown("**Managed Deals State**")
        st.dataframe(frame, width="stretch", hide_index=True)


def render_events() -> None:
    st.subheader("Events")
    events = storage.list_recent_events(limit=200)
    if not events:
        st.info("No events logged yet.")
        return

    rows = []
    for item in events:
        payload = dict(item.get("payload") or {})
        rows.append(
            {
                "Time": format_dt(item.get("time")),
                "Event": item.get("event"),
                "Symbol": payload.get("symbol", ""),
                "Decision": payload.get("decision", ""),
                "Message": payload.get("message", ""),
            }
        )
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)


def main() -> None:
    settings, worker_state = load_state()

    st.title(APP_NAME)
    st.caption("Worker-driven MT5 executor with passive Streamlit UI.")

    pages = ["Dashboard", "Mirror Settings", "Symbols", "Deals", "Events"]
    page = st.sidebar.radio("Page", pages)

    if page == "Dashboard":
        render_dashboard(settings, worker_state)
    elif page == "Mirror Settings":
        set_dashboard_reload_timer(None)
        render_mirror_settings(settings, worker_state)
    elif page == "Symbols":
        set_dashboard_reload_timer(None)
        render_symbol_settings(settings)
    elif page == "Deals":
        set_dashboard_reload_timer(None)
        render_deals()
    else:
        set_dashboard_reload_timer(None)
        render_events()


if __name__ == "__main__":
    main()
