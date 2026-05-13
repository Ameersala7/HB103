from __future__ import annotations

from typing import Any, Callable

import pandas as pd

from .bs_rules import (
    BS_RULE_MODE_TARGET_TABLE,
    is_ultimate_bs_rule_mode,
    latest_low_volatility,
    low_volatility_mask,
    ultimate_required_history,
    ultimate_side_from_packs,
)
from .constants import BASE_GET_COLUMNS, DEFAULT_TARGET_HEADERS


PATTERN_SHORT_MAP = {
    "In": "I",
    "Stop": "S",
    "Up": "U",
    "Down": "D",
    "React": "R",
}


def latest_nonblank(series: pd.Series | None) -> str:
    if series is None or len(series) == 0:
        return ""
    values = series.fillna("").astype(str).str.strip()
    values = values[values.ne("")]
    return "" if values.empty else str(values.iloc[-1]).strip()


def normalize_target_rules(target_df: pd.DataFrame) -> pd.DataFrame:
    frame = target_df.copy()
    for header in DEFAULT_TARGET_HEADERS:
        if header not in frame.columns:
            frame[header] = ""
    frame = frame[DEFAULT_TARGET_HEADERS].fillna("").astype(str)
    for column in frame.columns:
        frame[column] = frame[column].map(lambda value: value.strip())
    return frame


def effective_history_length(history_length: int, bs_rule_mode: str = BS_RULE_MODE_TARGET_TABLE) -> int:
    base_length = int(history_length)
    if is_ultimate_bs_rule_mode(bs_rule_mode):
        return max(base_length, ultimate_required_history(bs_rule_mode))
    return base_length


def longest_target_history(target_df: pd.DataFrame) -> int:
    max_history = 1
    for value in target_df.to_numpy().flatten():
        text = str(value).strip()
        if text:
            max_history = max(max_history, text.count("<") + 1)
    return max_history


def build_history_base(market_df: pd.DataFrame) -> pd.DataFrame:
    frame = market_df.copy().reset_index(drop=True)
    base = pd.DataFrame(index=frame.index.copy())
    base["1st"] = pd.RangeIndex(start=1, stop=len(frame) + 1)
    base["6th"] = base["1st"] + 5
    base["open_time"] = pd.to_datetime(frame["open_time"], errors="coerce")
    base["open"] = pd.to_numeric(frame["open"], errors="coerce")
    base["high"] = pd.to_numeric(frame["high"], errors="coerce")
    base["low"] = pd.to_numeric(frame["low"], errors="coerce")
    base["close"] = pd.to_numeric(frame["close"], errors="coerce")
    base["6th_Close"] = base["close"].shift(-5)
    previous_close = base["close"].shift(1)
    base["Change"] = ((base["close"] - previous_close) / base["close"]).fillna(0)
    return base


def build_pattern_me(base_df: pd.DataFrame) -> pd.Series:
    frow = base_df["1st"].tolist()
    sirow = base_df["6th"].tolist()
    op = base_df["open"].tolist()
    close = base_df["close"].tolist()
    close_end = base_df["6th_Close"].tolist()
    n = len(base_df)

    first_arr = [1 if op[idx] < close[idx] else -1 for idx in range(n)]
    dict_first = {frow[idx]: first_arr[idx] for idx in range(n)}
    dict_frow = {str(value): True for value in frow}

    all_in = [""] * n
    skip_left = 0
    react_at = 0

    for idx in range(n):
        position = idx + 1
        pattern = ""

        if react_at > 0 and position == react_at:
            pattern = "React"

        if skip_left == 0:
            eligible = str(sirow[idx]) in dict_frow
            if eligible:
                sixth_value = dict_first.get(sirow[idx], 0)
                grt = first_arr[idx] + sixth_value
                green = grt == 2
                red = grt == -2
                sixth_close = close_end[idx]
                if pd.notna(sixth_close):
                    if green:
                        if sixth_close > close[idx]:
                            pattern = "Up"
                            skip_left = 11
                            react_at = position + 6
                        elif sixth_close >= op[idx]:
                            pattern = "Stop"
                            skip_left = 5
                            react_at = 0
                        else:
                            pattern = "In"
                            skip_left = 5
                            react_at = 0
                    elif red:
                        if sixth_close < close[idx]:
                            pattern = "Down"
                            skip_left = 11
                            react_at = position + 6
                        elif sixth_close <= op[idx]:
                            pattern = "Stop"
                            skip_left = 5
                            react_at = 0
                        else:
                            pattern = "In"
                            skip_left = 5
                            react_at = 0
        else:
            skip_left -= 1

        all_in[idx] = pattern

    dict_pattern = {sirow[idx]: all_in[idx] for idx in range(n)}
    output = [dict_pattern.get(frow[idx], "") for idx in range(n)]
    return pd.Series(output, index=base_df.index, name="Pattern")


def build_pattern_packs(
    base_df: pd.DataFrame,
    history_length: int,
    target_df: pd.DataFrame,
    min_history_length: int | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    required_history = max(longest_target_history(target_df), int(min_history_length or 1))
    history_len = max(int(history_length), required_history)

    keep_rows = base_df.loc[base_df["Pattern"].isin(PATTERN_SHORT_MAP.keys()), ["1st", "Pattern"]].copy()
    compact_cols = [f"Pack{i}" for i in range(1, history_len + 1)] + ["FRow"]
    if keep_rows.empty:
        compact_df = pd.DataFrame(columns=compact_cols)
        spread_df = pd.DataFrame("", index=base_df.index, columns=compact_cols)
        spread_df["FRow"] = base_df["1st"]
        return compact_df, spread_df

    patterns = keep_rows["Pattern"].astype(str).tolist()
    frows = keep_rows["1st"].astype(int).tolist()

    compact_data: dict[str, list[Any]] = {column: [] for column in compact_cols}
    history_tokens: list[str] = []
    for pattern, frow in zip(patterns, frows):
        history_tokens.insert(0, pattern)
        if len(history_tokens) > history_len:
            history_tokens.pop()
        last_string = ""
        for depth in range(1, history_len + 1):
            effective_depth = min(depth, len(history_tokens))
            text = " < ".join(history_tokens[:effective_depth])
            if text:
                last_string = text
            compact_data[f"Pack{depth}"].append(last_string)
        compact_data["FRow"].append(frow)

    compact_df = pd.DataFrame(compact_data, columns=compact_cols)
    compact_by_frow = compact_df.set_index("FRow", drop=False)
    spread_data: dict[str, Any] = {}
    frow_series = base_df["1st"].astype(int)
    for column in compact_cols:
        if column == "FRow":
            spread_data[column] = base_df["1st"]
        else:
            spread_data[column] = frow_series.map(compact_by_frow[column]).fillna("")
    spread_df = pd.DataFrame(spread_data, index=base_df.index, columns=compact_cols)

    return compact_df, spread_df


def _pattern_exists(row_values: list[str], targets: list[str]) -> bool:
    targets_lower = {value.strip().lower() for value in targets if value.strip()}
    if not targets_lower:
        return False
    for value in row_values:
        if value and value.strip().lower() in targets_lower:
            return True
    return False


def build_ultimate_buy_sell(base_df: pd.DataFrame, compact_df: pd.DataFrame, bs_rule_mode: str = BS_RULE_MODE_TARGET_TABLE) -> pd.Series:
    if compact_df.empty:
        return pd.Series([""] * len(base_df), index=base_df.index, name="B/S")

    pack_columns = [column for column in compact_df.columns if column.startswith("Pack")]
    compact_patterns = compact_df[pack_columns].fillna("").astype(str)
    real_rows = compact_df["FRow"].astype(int).tolist()
    low_vol_by_row = dict(zip(base_df["1st"].astype(int).tolist(), low_volatility_mask(base_df["close"]).tolist()))

    compact_output: list[str] = []
    for row_idx, (_, row) in enumerate(compact_patterns.iterrows()):
        frow = real_rows[row_idx]
        row_values = [str(value).strip() for value in row.tolist()]
        compact_output.append(ultimate_side_from_packs(row_values, bool(low_vol_by_row.get(frow, False)), bs_rule_mode))

    compact_lookup = {real_rows[idx]: compact_output[idx] for idx in range(len(real_rows))}
    output = [compact_lookup.get(int(frow), "") for frow in base_df["1st"]]
    return pd.Series(output, index=base_df.index, name="B/S")


def build_buy_sell(
    base_df: pd.DataFrame,
    compact_df: pd.DataFrame,
    target_df: pd.DataFrame,
    default_side: str,
    bs_rule_mode: str = BS_RULE_MODE_TARGET_TABLE,
) -> pd.Series:
    if is_ultimate_bs_rule_mode(bs_rule_mode):
        return build_ultimate_buy_sell(base_df, compact_df, bs_rule_mode=bs_rule_mode)

    normalized_targets = normalize_target_rules(target_df)
    if compact_df.empty:
        return pd.Series([""] * len(base_df), index=base_df.index, name="B/S")

    active_columns = [column for column in normalized_targets.columns if str(column).strip()]
    target_inputs = {index + 1: normalized_targets[column].tolist() for index, column in enumerate(active_columns)}
    pack_columns = [column for column in compact_df.columns if column.startswith("Pack")]
    compact_patterns = compact_df[pack_columns].fillna("").astype(str)
    real_rows = compact_df["FRow"].astype(int).tolist()

    default_side_text = (default_side or "Sell").strip() or "Sell"
    last_bs = ""
    compact_output: list[str] = []

    for _, row in compact_patterns.iterrows():
        row_values = [str(value).strip() for value in row.tolist()]
        loop_a = _pattern_exists(row_values, target_inputs.get(1, []))
        loop_b = _pattern_exists(row_values, target_inputs.get(2, []))
        loop_c = _pattern_exists(row_values, target_inputs.get(3, []))
        loop_d = _pattern_exists(row_values, target_inputs.get(4, []))

        current = ""
        if loop_b:
            current = "Buy"
        elif loop_c:
            current = "Sell"
        elif loop_d:
            if not last_bs:
                current = default_side_text
            elif last_bs.strip().upper() == "BUY":
                current = "Buy"
            else:
                current = "Sell"
        elif loop_a:
            if not last_bs:
                current = default_side_text
            elif last_bs.strip().upper() == "BUY":
                current = "Sell"
            else:
                current = "Buy"

        compact_output.append(current)
        if current.strip():
            last_bs = current

    compact_lookup = {real_rows[idx]: compact_output[idx] for idx in range(len(real_rows))}
    output = [compact_lookup.get(int(frow), "") for frow in base_df["1st"]]
    return pd.Series(output, index=base_df.index, name="B/S")


def build_win_lose(
    base_df: pd.DataFrame,
    buy_win: float,
    buy_lose: float,
    progress: Callable[[], None] | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    actions = base_df["B/S"].fillna("").astype(str).str.strip().tolist()
    dat_times = pd.to_datetime(base_df["open_time"], errors="coerce").tolist()
    highs = pd.to_numeric(base_df["high"], errors="coerce").tolist()
    lows = pd.to_numeric(base_df["low"], errors="coerce").tolist()
    closes = pd.to_numeric(base_df["close"], errors="coerce").tolist()
    n = len(base_df)

    p_bw = float(buy_win)
    p_bl = float(buy_lose)
    p_sw = -p_bw
    p_sl = -p_bl
    p_win = p_bw
    max_time = max([value for value in dat_times if pd.notna(value)], default=None)

    out = [[None, "", None, None, None, None, None] for _ in range(n)]
    summary = {
        "sum_win_lose": 0.0,
        "count_win": 0,
        "count_lose": 0,
        "count_open_hook": 0,
        "min_drop": None,
        "min_total_risk": None,
    }

    for i in range(n):
        if progress is not None and i % 500 == 0:
            progress()
        action = actions[i]
        if action == "":
            continue

        is_buy = action.upper() == "BUY"
        entry_close = float(closes[i])
        tgt_bw = entry_close + (entry_close * p_bw)
        tgt_bl = entry_close + (entry_close * p_bl)
        tgt_sw = entry_close + (entry_close * p_sw)
        tgt_sl = entry_close + (entry_close * p_sl)

        idx_bw = idx_bl = idx_sw = idx_sl = None
        idx_bh = idx_sh = None

        for j in range(i + 1, n):
            if idx_bw is None and highs[j] >= tgt_bw:
                idx_bw = j
            if idx_bl is None and lows[j] <= tgt_bl:
                idx_bl = j
            if idx_sw is None and lows[j] <= tgt_sw:
                idx_sw = j
            if idx_sl is None and highs[j] >= tgt_sl:
                idx_sl = j
            if idx_bw is not None and idx_bl is not None and idx_sw is not None and idx_sl is not None:
                break

        win_time = lose_time = None
        status = ""
        hook = None
        drop_value = None
        wl_value = None

        if is_buy:
            if idx_bw is None:
                status = "Live" if idx_bl is None else "Lose"
            else:
                status = "Win" if idx_bl is None or idx_bw < idx_bl else "Lose"

            if status == "Lose":
                for j in range(idx_bl + 1, n):
                    if highs[j] >= entry_close:
                        idx_bh = j
                        break
                hook = "Open" if idx_bh is None else dat_times[idx_bh]

            close_idx = (n - 1) if idx_bw is None else idx_bw
            if idx_bh is not None and idx_bh < close_idx:
                close_idx = idx_bh

            window_low = min(lows[i : close_idx + 1]) if close_idx >= i else lows[i]
            drop_value = (window_low - entry_close) / entry_close

            if status in {"Live", ""}:
                wl_value = None
            elif status == "Win":
                wl_value = p_win
            elif hook not in {None, "", "Open"}:
                wl_value = 0.0
            else:
                wl_value = drop_value

            win_time = None if idx_bw is None else dat_times[idx_bw]
            lose_time = None if idx_bl is None else dat_times[idx_bl]
        else:
            if idx_sw is None:
                status = "Live" if idx_sl is None else "Lose"
            else:
                status = "Win" if idx_sl is None or idx_sw < idx_sl else "Lose"

            if status == "Lose":
                for j in range(idx_sl + 1, n):
                    if lows[j] <= entry_close:
                        idx_sh = j
                        break
                hook = "Open" if idx_sh is None else dat_times[idx_sh]

            close_idx = (n - 1) if idx_sw is None else idx_sw
            if idx_sh is not None and idx_sh < close_idx:
                close_idx = idx_sh

            window_high = max(highs[i : close_idx + 1]) if close_idx >= i else highs[i]
            drop_value = (entry_close - window_high) / entry_close

            if status in {"Live", ""}:
                wl_value = None
            elif status == "Win":
                wl_value = p_win
            elif hook not in {None, "", "Open"}:
                wl_value = 0.0
            else:
                wl_value = drop_value

            win_time = None if idx_sw is None else dat_times[idx_sw]
            lose_time = None if idx_sl is None else dat_times[idx_sl]

        out[i] = [wl_value, status, win_time, lose_time, hook, drop_value, None]

        if wl_value is not None:
            summary["sum_win_lose"] += float(wl_value)
        if status == "Win":
            summary["count_win"] += 1
        if status == "Lose":
            summary["count_lose"] += 1
        if hook == "Open":
            summary["count_open_hook"] += 1

        if drop_value is not None:
            summary["min_drop"] = drop_value if summary["min_drop"] is None else min(summary["min_drop"], drop_value)

    for i in range(n):
        if progress is not None and i % 500 == 0:
            progress()
        action = actions[i]
        if action == "":
            continue

        cur_date = dat_times[i]
        if pd.isna(cur_date):
            continue

        cur_side = action.strip().upper()
        cur_win_time = out[i][2]
        cur_hook = out[i][4]

        if cur_hook == "Open":
            real_end = max_time
        elif cur_win_time is None or pd.isna(cur_win_time):
            real_end = cur_hook
        elif cur_hook in {None, ""}:
            real_end = cur_win_time
        else:
            real_end = cur_win_time if cur_win_time <= cur_hook else cur_hook

        if real_end is None or pd.isna(real_end):
            continue

        total_risk = 0.0
        for k in range(n):
            if actions[k].strip().upper() != cur_side:
                continue
            trade_time = dat_times[k]
            if pd.isna(trade_time):
                continue
            if cur_date <= trade_time <= real_end:
                drop_value = out[k][5]
                if drop_value is not None and not pd.isna(drop_value):
                    total_risk += float(drop_value)

        out[i][6] = total_risk
        summary["min_total_risk"] = total_risk if summary["min_total_risk"] is None else min(summary["min_total_risk"], total_risk)

    result = pd.DataFrame(
        out,
        columns=["W/L", "Status", "Win Time", "Lost Time", "Hook", "Drop", "Risk"],
        index=base_df.index,
    )
    return result, summary


def build_full_get_dataset(
    market_df: pd.DataFrame,
    history_length: int,
    default_side: str,
    buy_win: float,
    buy_lose: float,
    target_df: pd.DataFrame,
    progress: Callable[[], None] | None = None,
    include_win_lose: bool = True,
    bs_rule_mode: str = BS_RULE_MODE_TARGET_TABLE,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    targets = normalize_target_rules(target_df)
    min_history_length = effective_history_length(history_length, bs_rule_mode)
    if progress is not None:
        progress()
    base_df = build_history_base(market_df)
    base_df["Pattern"] = build_pattern_me(base_df)
    if progress is not None:
        progress()
    compact_df, spread_df = build_pattern_packs(base_df, history_length, targets, min_history_length=min_history_length)
    if progress is not None:
        progress()
    base_df["B/S"] = build_buy_sell(base_df, compact_df, targets, default_side, bs_rule_mode=bs_rule_mode)
    if progress is not None:
        progress()
    if include_win_lose:
        win_lose_df, summary = build_win_lose(base_df, buy_win, buy_lose, progress=progress)
    else:
        win_lose_df = pd.DataFrame(
            {
                "W/L": [None] * len(base_df),
                "Status": [""] * len(base_df),
                "Win Time": [None] * len(base_df),
                "Lost Time": [None] * len(base_df),
                "Hook": [None] * len(base_df),
                "Drop": [None] * len(base_df),
                "Risk": [None] * len(base_df),
            },
            index=base_df.index,
        )
        summary = {
            "sum_win_lose": 0.0,
            "count_win": 0,
            "count_lose": 0,
            "count_open_hook": 0,
            "min_drop": None,
            "min_total_risk": None,
        }

    result_df = pd.concat([base_df, win_lose_df, spread_df.drop(columns=["FRow"])], axis=1)
    ordered_columns = BASE_GET_COLUMNS + [column for column in result_df.columns if column.startswith("Pack")]
    ordered = result_df[ordered_columns].copy()
    if progress is not None:
        progress()
    return ordered.reset_index(drop=True), summary


def build_live_snapshot(
    get_df: pd.DataFrame,
    new_bar: pd.Series | dict[str, Any],
    history_length: int,
    target_df: pd.DataFrame,
    default_side: str = "Sell",
    last_pack_override: str | None = None,
    last_bs_override: str | None = None,
    bs_rule_mode: str = BS_RULE_MODE_TARGET_TABLE,
) -> dict[str, Any]:
    if isinstance(new_bar, dict):
        new_bar = pd.Series(new_bar)

    if get_df.empty:
        raise ValueError("Cannot build a live snapshot without existing Get history.")

    recent_rows = get_df.tail(6).iloc[::-1].reset_index(drop=True)
    if len(recent_rows) < 6:
        raise ValueError("Live executor needs the last 6 Get rows.")

    latest_existing = get_df.iloc[-1]
    new_first = int(latest_existing["1st"]) + 1
    new_row = {
        "1st": new_first,
        "6th": new_first + 5,
        "open_time": pd.to_datetime(new_bar["open_time"], errors="coerce"),
        "open": float(new_bar["open"]),
        "high": float(new_bar["high"]),
        "low": float(new_bar["low"]),
        "close": float(new_bar["close"]),
        "6th_Close": None,
        "Change": (float(recent_rows.iloc[0]["close"]) - float(new_bar["close"])) / float(new_bar["close"]) if float(new_bar["close"]) else 0.0,
        "Pattern": "",
        "B/S": "",
        "W/L": None,
        "Status": "",
        "Win Time": None,
        "Lost Time": None,
        "Hook": None,
        "Drop": None,
        "Risk": None,
    }

    pattern_anchor = recent_rows.iloc[4]
    react_row = recent_rows.iloc[5]
    first = 1 if float(pattern_anchor["open"]) < float(pattern_anchor["close"]) else -1
    sixth = 1 if float(new_row["open"]) < float(new_row["close"]) else -1
    grt = first + sixth
    green = grt == 2
    red = grt == -2

    action = ""
    stop = ""
    in_value = ""
    if green:
        if float(new_row["close"]) > float(pattern_anchor["close"]):
            action = "Up"
        elif float(new_row["close"]) <= float(pattern_anchor["close"]):
            stop = "Stop" if float(new_row["close"]) >= float(pattern_anchor["open"]) else ""
            in_value = "In" if float(new_row["close"]) < float(pattern_anchor["open"]) else ""
    elif red:
        if float(new_row["close"]) < float(pattern_anchor["close"]):
            action = "Down"
        elif float(new_row["close"]) >= float(pattern_anchor["close"]):
            stop = "Stop" if float(new_row["close"]) <= float(pattern_anchor["open"]) else ""
            in_value = "In" if float(new_row["close"]) > float(pattern_anchor["open"]) else ""

    signals = in_value if stop == "" else stop
    pattern = action if signals == "" else signals
    prior_patterns = [str(value).strip() for value in recent_rows.iloc[:5]["Pattern"].tolist() if str(value).strip()]
    if str(react_row["Pattern"]).strip() in {"Up", "Down"}:
        new_row["Pattern"] = "React"
    elif not prior_patterns:
        new_row["Pattern"] = pattern

    pack_columns = [column for column in get_df.columns if column.startswith("Pack")]
    history_depth = effective_history_length(history_length, bs_rule_mode)
    max_pack_column = f"Pack{history_depth}"
    if max_pack_column not in get_df.columns and pack_columns:
        max_pack_column = pack_columns[-1]
    if last_pack_override is None:
        last_pack = latest_nonblank(get_df[max_pack_column]) if max_pack_column in get_df.columns else ""
    else:
        last_pack = str(last_pack_override or "").strip()
    if last_bs_override is None:
        last_bs = latest_nonblank(get_df["B/S"]) if "B/S" in get_df.columns else ""
    else:
        last_bs = str(last_bs_override or "").strip()

    pack_history: list[str] = []
    if new_row["Pattern"]:
        combined_tokens = [new_row["Pattern"]]
        if last_pack:
            combined_tokens.extend([piece.strip() for piece in last_pack.split("<") if piece.strip()])
        pack_history = [" < ".join(combined_tokens[:depth]) for depth in range(1, min(len(combined_tokens), history_depth) + 1)]

    decision = ""
    low_volatility_ok = False
    if is_ultimate_bs_rule_mode(bs_rule_mode):
        low_volatility_ok = latest_low_volatility(get_df["close"], next_close=new_row["close"])
        decision = ultimate_side_from_packs(pack_history, low_volatility_ok, bs_rule_mode)
    else:
        targets = normalize_target_rules(target_df)
        loop_a = _pattern_exists(pack_history, targets["On/Off"].tolist())
        loop_b = _pattern_exists(pack_history, targets["Over Buy"].tolist())
        loop_c = _pattern_exists(pack_history, targets["Over Sell"].tolist())
        loop_d = _pattern_exists(pack_history, targets["Skip"].tolist())

        default_side_text = (default_side or "Sell").strip() or "Sell"
        if loop_b:
            decision = "Buy"
        elif loop_c:
            decision = "Sell"
        elif loop_d:
            if not last_bs:
                decision = default_side_text
            elif last_bs.strip().upper() == "BUY":
                decision = "Buy"
            else:
                decision = "Sell"
        elif loop_a:
            if not last_bs:
                decision = default_side_text
            elif last_bs.strip().upper() == "BUY":
                decision = "Sell"
            else:
                decision = "Buy"
    new_row["B/S"] = decision

    ordered_snapshot_columns = list(recent_rows.columns)
    new_snapshot_row = {column: new_row.get(column) for column in ordered_snapshot_columns}
    snapshot_rows = pd.DataFrame([new_snapshot_row, *recent_rows.to_dict(orient="records")], columns=ordered_snapshot_columns)
    return {
        "new_row": new_row,
        "recent_rows": recent_rows,
        "snapshot_rows": snapshot_rows,
        "pack_history": pack_history,
        "decision": decision,
        "last_pack": last_pack,
        "last_bs": last_bs,
        "signal_price": float(new_row["close"]),
        "low_volatility_ok": low_volatility_ok,
    }


def append_live_row(get_df: pd.DataFrame, snapshot: dict[str, Any], history_length: int) -> pd.DataFrame:
    frame = get_df.copy()
    row = dict(snapshot["new_row"])
    for depth in range(1, int(history_length) + 1):
        row[f"Pack{depth}"] = snapshot["pack_history"][depth - 1] if depth - 1 < len(snapshot["pack_history"]) else ""
    row["W/L"] = None
    row["Status"] = ""
    row["Win Time"] = None
    row["Lost Time"] = None
    row["Hook"] = None
    row["Drop"] = None
    row["Risk"] = None

    ordered_columns = list(frame.columns)
    missing = [column for column in row.keys() if column not in ordered_columns]
    if missing:
        ordered_columns.extend(missing)
        for column in missing:
            frame[column] = ""

    row_record = {column: row.get(column) for column in ordered_columns}
    return pd.concat([frame, pd.DataFrame([row_record], columns=ordered_columns)], ignore_index=True)


def build_existing_row_snapshot(dataset: pd.DataFrame, row_index: int, history_length: int) -> dict[str, Any]:
    frame = dataset.copy().reset_index(drop=True)
    if frame.empty or row_index < 0 or row_index >= len(frame):
        raise ValueError("Cannot build a snapshot without a valid dataset row.")

    new_row_series = frame.iloc[row_index].copy()
    previous_rows = frame.iloc[max(0, row_index - 6) : row_index].iloc[::-1].reset_index(drop=True)
    ordered_columns = list(frame.columns)
    new_snapshot_row = {column: new_row_series.get(column) for column in ordered_columns}
    snapshot_rows = pd.DataFrame([new_snapshot_row, *previous_rows.to_dict(orient="records")], columns=ordered_columns)

    previous_frame = frame.iloc[:row_index].copy()
    pack_columns = [column for column in frame.columns if column.startswith("Pack")]
    max_pack_column = f"Pack{int(history_length)}"
    if max_pack_column not in frame.columns and pack_columns:
        max_pack_column = pack_columns[-1]

    pack_history: list[str] = []
    for depth in range(1, int(history_length) + 1):
        column = f"Pack{depth}"
        if column not in frame.columns:
            continue
        raw_value = new_row_series.get(column)
        value = "" if pd.isna(raw_value) else str(raw_value).strip()
        if not value:
            continue
        pack_history.append(value)

    last_pack = latest_nonblank(previous_frame[max_pack_column]) if not previous_frame.empty and max_pack_column in previous_frame.columns else ""
    last_bs = latest_nonblank(previous_frame["B/S"]) if not previous_frame.empty and "B/S" in previous_frame.columns else ""
    decision_raw = new_row_series.get("B/S")
    signal_price_raw = new_row_series.get("close")
    return {
        "new_row": dict(new_row_series),
        "recent_rows": previous_rows,
        "snapshot_rows": snapshot_rows,
        "pack_history": pack_history,
        "decision": "" if pd.isna(decision_raw) else str(decision_raw).strip(),
        "last_pack": last_pack,
        "last_bs": last_bs,
        "signal_price": None if pd.isna(signal_price_raw) else float(signal_price_raw),
    }


def first_unresolved_trade_index(get_df: pd.DataFrame) -> int | None:
    if get_df.empty or "B/S" not in get_df.columns:
        return None
    actions = get_df["B/S"].fillna("").astype(str).str.strip()
    status = get_df.get("Status", pd.Series("", index=get_df.index)).fillna("").astype(str).str.strip()
    hook = get_df.get("Hook", pd.Series("", index=get_df.index)).fillna("").astype(str).str.strip()
    mask = actions.ne("") & (status.isin(["", "Live"]) | hook.eq("Open"))
    indices = get_df.index[mask].tolist()
    return None if not indices else int(indices[0])


def recompute_winlose_from_index(
    get_df: pd.DataFrame,
    start_index: int,
    buy_win: float,
    buy_lose: float,
    progress: Callable[[], None] | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    if start_index < 0:
        start_index = 0
    if start_index >= len(get_df):
        return get_df.copy(), {
            "sum_win_lose": 0.0,
            "count_win": 0,
            "count_lose": 0,
            "count_open_hook": 0,
            "min_drop": None,
            "min_total_risk": None,
        }

    frame = get_df.copy().reset_index(drop=True)
    subset = frame.iloc[start_index:].copy()
    subset_base = subset[["1st", "6th", "open_time", "open", "high", "low", "close", "6th_Close", "Change", "Pattern", "B/S"]].copy()
    subset_results, summary = build_win_lose(subset_base, buy_win, buy_lose, progress=progress)

    for column in subset_results.columns:
        values = subset_results[column]
        if column in {"Status", "Hook"}:
            if column in frame.columns:
                frame[column] = frame[column].astype(object)
            values = values.map(_serialize_text_value).astype(object)
            frame.iloc[start_index:, frame.columns.get_loc(column)] = list(values)
            continue
        frame.loc[start_index:, column] = values.to_numpy()
    return frame, summary


def _serialize_text_value(value: Any) -> str:
    if value is None or pd.isna(value):
        return ""
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    parsed = pd.to_datetime(value, errors="coerce")
    if not pd.isna(parsed):
        return pd.Timestamp(parsed).isoformat()
    return str(value)


def dataset_overview(dataset: pd.DataFrame, history_length: int) -> dict[str, Any]:
    if dataset.empty:
        return {
            "rows": 0,
            "last_time": None,
            "last_pattern": "",
            "last_bs": "",
            "last_bs_time": None,
            "last_pack": "",
            "profit_lost": None,
            "count_win": 0,
            "count_lose": 0,
            "count_open": 0,
            "min_drop": None,
            "min_risk": None,
        }

    pack_col = f"Pack{history_length}"
    if pack_col not in dataset.columns:
        pack_candidates = [column for column in dataset.columns if column.startswith("Pack")]
        pack_col = pack_candidates[-1] if pack_candidates else ""

    status = dataset.get("Status", pd.Series("", index=dataset.index)).fillna("").astype(str).str.strip()
    hook = dataset.get("Hook", pd.Series("", index=dataset.index)).fillna("").astype(str).str.strip()
    bs_series = dataset.get("B/S", pd.Series("", index=dataset.index)).fillna("").astype(str).str.strip()
    bs_rows = dataset.loc[bs_series.ne("")].copy()
    return {
        "rows": len(dataset),
        "last_time": pd.to_datetime(dataset["open_time"].iloc[-1], errors="coerce"),
        "last_pattern": latest_nonblank(dataset["Pattern"]) if "Pattern" in dataset.columns else "",
        "last_bs": latest_nonblank(bs_series),
        "last_bs_time": None if bs_rows.empty else pd.to_datetime(bs_rows["open_time"].iloc[-1], errors="coerce"),
        "last_pack": latest_nonblank(dataset[pack_col]) if pack_col else "",
        "profit_lost": pd.to_numeric(dataset.get("W/L"), errors="coerce").dropna().sum() if "W/L" in dataset.columns else None,
        "count_win": int((status == "Win").sum()),
        "count_lose": int((status == "Lose").sum()),
        "count_open": int(hook.eq("Open").sum()),
        "min_drop": None if "Drop" not in dataset.columns else pd.to_numeric(dataset["Drop"], errors="coerce").dropna().min(),
        "min_risk": None if "Risk" not in dataset.columns else pd.to_numeric(dataset["Risk"], errors="coerce").dropna().min(),
    }
