from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hb102.constants import DEFAULT_BUY_LOSE
from hb102.storage import AppStorage


@dataclass
class ChargeSignal:
    symbol: str
    timeframe: str
    row_number: int
    signal_time: str
    side: str
    entry_price: float
    lose_price: float
    charge_zone_price: float
    charge_zone_closest_price: float | None
    charge_zone_breakeven_gap_pct: float | None
    first_loss_time: str
    charge_zone_time: str
    second_loss_time: str
    breakeven_time: str
    worst_price_before_breakeven: float | None
    charge_sequence: bool
    charge: bool
    charge_pct: float | None
    charge_threshold_pct: float
    bars_to_first_loss: int | None
    bars_to_charge_zone: int | None
    bars_to_second_loss: int | None
    bars_charge_zone_to_second_loss: int | None
    status: str
    win_time: str
    lost_time: str
    hook: str


def parse_symbol_timeframe(path: Path) -> tuple[str, str]:
    parts = path.stem.rsplit("_", 1)
    if len(parts) == 2:
        return parts[0].upper(), parts[1].upper()
    return path.stem.upper(), "M15"


def fmt_time(value: Any) -> str:
    timestamp = pd.to_datetime(value, errors="coerce")
    if pd.isna(timestamp):
        return ""
    return pd.Timestamp(timestamp).isoformat()


def closest_charge_zone_price(
    is_buy: bool,
    highs: np.ndarray,
    lows: np.ndarray,
    entry_price: float,
    start_idx: int | None,
    stop_idx: int,
) -> tuple[float | None, float | None]:
    if start_idx is None or stop_idx <= start_idx:
        return None, None

    if is_buy:
        candidates = highs[start_idx:stop_idx]
        candidates = candidates[np.isfinite(candidates)]
        if len(candidates) == 0:
            return None, None
        closest = min(float(np.nanmax(candidates)), entry_price)
        gap = max(0.0, (entry_price - closest) / entry_price)
        return closest, gap

    candidates = lows[start_idx:stop_idx]
    candidates = candidates[np.isfinite(candidates)]
    if len(candidates) == 0:
        return None, None
    closest = max(float(np.nanmin(candidates)), entry_price)
    gap = max(0.0, (closest - entry_price) / entry_price)
    return closest, gap


def lifecycle_allows_second_loss(second_loss_time: Any, lost_time: Any, win_time: Any, hook: Any) -> bool:
    second = pd.to_datetime(second_loss_time, errors="coerce")
    lost = pd.to_datetime(lost_time, errors="coerce")
    win = pd.to_datetime(win_time, errors="coerce")
    hook_time = pd.to_datetime("" if str(hook or "").strip().lower() == "open" else hook, errors="coerce")

    if pd.isna(second) or pd.isna(lost):
        return False
    if second <= lost:
        return False
    if not pd.isna(win) and second >= win:
        return False
    if not pd.isna(hook_time) and second >= hook_time:
        return False
    return True


def signal_row(
    symbol: str,
    timeframe: str,
    row_number: int,
    signal_time: Any,
    side: str,
    entry_price: float,
    lose_price: float,
    charge_zone_price: float,
    charge_threshold_pct: float,
    status: str,
    win_time: Any,
    lost_time: Any,
    hook: str,
    first_loss_idx: int | None = None,
    charge_zone_idx: int | None = None,
    second_loss_idx: int | None = None,
    breakeven_idx: int | None = None,
    charge_zone_closest_price: float | None = None,
    charge_zone_breakeven_gap_pct: float | None = None,
    worst_price: float | None = None,
    charge_pct: float | None = None,
    times: np.ndarray | None = None,
    signal_idx: int | None = None,
) -> ChargeSignal:
    sequence = second_loss_idx is not None
    charge = bool(sequence and charge_pct is not None and charge_pct >= charge_threshold_pct)
    return ChargeSignal(
        symbol=symbol,
        timeframe=timeframe,
        row_number=int(row_number),
        signal_time=fmt_time(signal_time),
        side=side.title(),
        entry_price=float(entry_price),
        lose_price=float(lose_price),
        charge_zone_price=float(charge_zone_price),
        charge_zone_closest_price=None if charge_zone_closest_price is None else float(charge_zone_closest_price),
        charge_zone_breakeven_gap_pct=None if charge_zone_breakeven_gap_pct is None else float(charge_zone_breakeven_gap_pct),
        first_loss_time="" if first_loss_idx is None or times is None else fmt_time(times[first_loss_idx]),
        charge_zone_time="" if charge_zone_idx is None or times is None else fmt_time(times[charge_zone_idx]),
        second_loss_time="" if second_loss_idx is None or times is None else fmt_time(times[second_loss_idx]),
        breakeven_time="" if breakeven_idx is None or times is None else fmt_time(times[breakeven_idx]),
        worst_price_before_breakeven=None if worst_price is None else float(worst_price),
        charge_sequence=bool(sequence),
        charge=charge,
        charge_pct=None if charge_pct is None else float(charge_pct),
        charge_threshold_pct=float(charge_threshold_pct),
        bars_to_first_loss=None if first_loss_idx is None or signal_idx is None else int(first_loss_idx - signal_idx),
        bars_to_charge_zone=None if charge_zone_idx is None or signal_idx is None else int(charge_zone_idx - signal_idx),
        bars_to_second_loss=None if second_loss_idx is None or signal_idx is None else int(second_loss_idx - signal_idx),
        bars_charge_zone_to_second_loss=None if second_loss_idx is None or charge_zone_idx is None else int(second_loss_idx - charge_zone_idx),
        status=str(status),
        win_time=fmt_time(win_time),
        lost_time=fmt_time(lost_time),
        hook=str(hook or ""),
    )


def scan_charge_signals(
    frame: pd.DataFrame,
    symbol: str,
    timeframe: str,
    loss_fraction: float,
    charge_zone_fraction: float,
    charge_min_fraction: float,
) -> list[ChargeSignal]:
    required = {"1st", "open_time", "high", "low", "close", "B/S"}
    if frame.empty or not required.issubset(frame.columns):
        return []

    data = frame.sort_values("open_time").reset_index(drop=True).copy()
    times = pd.to_datetime(data["open_time"], errors="coerce").to_numpy()
    highs = pd.to_numeric(data["high"], errors="coerce").to_numpy(dtype=float)
    lows = pd.to_numeric(data["low"], errors="coerce").to_numpy(dtype=float)
    closes = pd.to_numeric(data["close"], errors="coerce").to_numpy(dtype=float)
    row_numbers = pd.to_numeric(data["1st"], errors="coerce").fillna(0).astype(int).to_numpy()
    sides = data["B/S"].fillna("").astype(str).str.strip().str.upper().to_numpy()
    statuses = data.get("Status", pd.Series("", index=data.index)).fillna("").astype(str).to_numpy()
    win_times = data.get("Win Time", pd.Series("", index=data.index)).to_numpy()
    lost_times = data.get("Lost Time", pd.Series("", index=data.index)).to_numpy()
    hooks = data.get("Hook", pd.Series("", index=data.index)).fillna("").astype(str).to_numpy()

    results: list[ChargeSignal] = []
    signal_indices = np.flatnonzero(np.isin(sides, ["BUY", "SELL"]))
    n = len(data)

    for i in signal_indices:
        side = str(sides[i])
        entry = float(closes[i])
        if not np.isfinite(entry) or entry <= 0:
            continue

        is_buy = side == "BUY"
        if is_buy:
            lose_price = entry * (1.0 - loss_fraction)
            charge_zone_price = entry * (1.0 - charge_zone_fraction)
        else:
            lose_price = entry * (1.0 + loss_fraction)
            charge_zone_price = entry * (1.0 + charge_zone_fraction)

        base_kwargs = dict(
            symbol=symbol,
            timeframe=timeframe,
            row_number=int(row_numbers[i]),
            signal_time=times[i],
            side=side,
            entry_price=entry,
            lose_price=lose_price,
            charge_zone_price=charge_zone_price,
                charge_threshold_pct=charge_min_fraction,
            status=str(statuses[i]),
            win_time=win_times[i],
            lost_time=lost_times[i],
            hook=str(hooks[i]),
            times=times,
            signal_idx=int(i),
        )

        first_loss_idx = None
        for j in range(i + 1, n):
            if is_buy and lows[j] <= lose_price:
                first_loss_idx = j
                break
            if not is_buy and highs[j] >= lose_price:
                first_loss_idx = j
                break

        if first_loss_idx is None:
            results.append(signal_row(**base_kwargs))
            continue

        charge_zone_idx = None
        for j in range(first_loss_idx + 1, n):
            if is_buy:
                if highs[j] >= entry:
                    break
                if highs[j] >= charge_zone_price:
                    charge_zone_idx = j
                    break
            else:
                if lows[j] <= entry:
                    break
                if lows[j] <= charge_zone_price:
                    charge_zone_idx = j
                    break

        if charge_zone_idx is None:
            results.append(signal_row(**base_kwargs, first_loss_idx=first_loss_idx))
            continue

        second_loss_idx = None
        breakeven_before_second_idx = None
        for j in range(charge_zone_idx + 1, n):
            if is_buy:
                if highs[j] >= entry:
                    breakeven_before_second_idx = j
                    break
                if lows[j] <= lose_price:
                    second_loss_idx = j
                    break
            else:
                if lows[j] <= entry:
                    breakeven_before_second_idx = j
                    break
                if highs[j] >= lose_price:
                    second_loss_idx = j
                    break

        closest_stop_idx = second_loss_idx if second_loss_idx is not None else (breakeven_before_second_idx + 1 if breakeven_before_second_idx is not None else n)
        charge_zone_closest_price, charge_zone_breakeven_gap_pct = closest_charge_zone_price(
            is_buy=is_buy,
            highs=highs,
            lows=lows,
            entry_price=entry,
            start_idx=charge_zone_idx,
            stop_idx=closest_stop_idx,
        )

        if second_loss_idx is None:
            results.append(
                signal_row(
                    **base_kwargs,
                    first_loss_idx=first_loss_idx,
                    charge_zone_idx=charge_zone_idx,
                    breakeven_idx=breakeven_before_second_idx,
                    charge_zone_closest_price=charge_zone_closest_price,
                    charge_zone_breakeven_gap_pct=charge_zone_breakeven_gap_pct,
                )
            )
            continue

        second_loss_time = times[second_loss_idx]
        if not lifecycle_allows_second_loss(second_loss_time, lost_times[i], win_times[i], hooks[i]):
            results.append(
                signal_row(
                    **base_kwargs,
                    first_loss_idx=first_loss_idx,
                    charge_zone_idx=charge_zone_idx,
                    charge_zone_closest_price=charge_zone_closest_price,
                    charge_zone_breakeven_gap_pct=charge_zone_breakeven_gap_pct,
                )
            )
            continue

        breakeven_idx = None
        for j in range(second_loss_idx + 1, n):
            if is_buy and highs[j] >= entry:
                breakeven_idx = j
                break
            if not is_buy and lows[j] <= entry:
                breakeven_idx = j
                break

        end_idx = breakeven_idx if breakeven_idx is not None else n
        if is_buy:
            worst_price = float(np.nanmin(lows[second_loss_idx:end_idx]))
            charge_fraction = max(0.0, (lose_price - worst_price) / entry)
        else:
            worst_price = float(np.nanmax(highs[second_loss_idx:end_idx]))
            charge_fraction = max(0.0, (worst_price - lose_price) / entry)

        results.append(
            signal_row(
                **base_kwargs,
                first_loss_idx=first_loss_idx,
                charge_zone_idx=charge_zone_idx,
                second_loss_idx=second_loss_idx,
                breakeven_idx=breakeven_idx,
                charge_zone_closest_price=charge_zone_closest_price,
                charge_zone_breakeven_gap_pct=charge_zone_breakeven_gap_pct,
                worst_price=worst_price,
                charge_pct=charge_fraction,
            )
        )

    return results


def summarize(results_df: pd.DataFrame) -> pd.DataFrame:
    if results_df.empty:
        return pd.DataFrame()

    grouped = results_df.groupby(["symbol", "side"], as_index=False).agg(
        signals=("row_number", "count"),
        charge_sequences=("charge_sequence", "sum"),
        charges=("charge", "sum"),
        avg_charge_pct=("charge_pct", "mean"),
        median_charge_pct=("charge_pct", "median"),
        max_charge_pct=("charge_pct", "max"),
        avg_charge_zone_breakeven_gap_pct=("charge_zone_breakeven_gap_pct", "mean"),
        median_charge_zone_breakeven_gap_pct=("charge_zone_breakeven_gap_pct", "median"),
        median_bars_to_second_loss=("bars_to_second_loss", "median"),
    )
    grouped["charge_sequences"] = grouped["charge_sequences"].astype(int)
    grouped["charges"] = grouped["charges"].astype(int)
    grouped["sequence_per_signal"] = grouped["charge_sequences"] / grouped["signals"].replace(0, np.nan)
    grouped["charge_per_signal"] = grouped["charges"] / grouped["signals"].replace(0, np.nan)
    grouped["charge_over_sequence"] = grouped["charges"] / grouped["charge_sequences"].replace(0, np.nan)
    return grouped.fillna(0.0)


def write_csv_with_lock_fallback(frame: pd.DataFrame, path: Path) -> Path:
    try:
        frame.to_csv(path, index=False)
        return path
    except PermissionError:
        fallback = path.with_name(f"{path.stem}_new{path.suffix}")
        frame.to_csv(fallback, index=False)
        return fallback


def main() -> None:
    parser = argparse.ArgumentParser(description="Scan saved HB102 history for the Charge pattern.")
    parser.add_argument("--loss-pct", type=float, default=None, help="Loss threshold as a decimal. Defaults to abs(symbol buy_lose).")
    parser.add_argument("--charge-zone-pct", type=float, default=0.0020, help="Charge-zone threshold as a decimal. Default: 0.0020.")
    parser.add_argument("--charge-min-pct", type=float, default=0.0040, help="Minimum adverse move after Charge as a decimal. Default: 0.0040.")
    parser.add_argument("--all-built", action="store_true", help="Scan every parquet file in the active broker data profile.")
    parser.add_argument("--output", type=Path, default=None, help="CSV output path for signal-level Charge results.")
    args = parser.parse_args()

    storage = AppStorage(ROOT)
    settings = storage.load_settings()
    storage.set_active_settings(settings)
    symbol_dir = storage.symbol_dir_for(settings)

    files = sorted(symbol_dir.glob("*.parquet"))
    if not args.all_built:
        wanted = {
            f"{symbol}_{settings.symbols[symbol].timeframe}".upper()
            for symbol in settings.watchlist
            if symbol in settings.symbols and settings.symbols[symbol].enabled
        }
        files = [path for path in files if path.stem.upper() in wanted]

    all_results: list[ChargeSignal] = []
    columns = ["1st", "open_time", "high", "low", "close", "B/S", "Status", "Win Time", "Lost Time", "Hook"]

    for path in files:
        symbol, timeframe = parse_symbol_timeframe(path)
        symbol_settings = settings.symbols.get(symbol)
        loss_fraction = abs(float(args.loss_pct if args.loss_pct is not None else getattr(symbol_settings, "buy_lose", DEFAULT_BUY_LOSE)))
        frame = pd.read_parquet(path, columns=columns)
        all_results.extend(
            scan_charge_signals(
                frame,
                symbol=symbol,
                timeframe=timeframe,
                loss_fraction=loss_fraction,
                charge_zone_fraction=abs(float(args.charge_zone_pct)),
                charge_min_fraction=abs(float(args.charge_min_pct)),
            )
        )

    summary_source_df = pd.DataFrame([asdict(result) for result in all_results])
    summary_df = summarize(summary_source_df)
    results_df = summary_source_df.copy()
    if not results_df.empty:
        results_df = results_df.rename(
            columns={
                "charge": "Charge",
                "charge_pct": "Charge %",
                "charge_zone_closest_price": "Charge Zone Closest Price",
                "charge_zone_breakeven_gap_pct": "Charge Zone Breakeven Gap %",
            }
        )

    output_path = args.output or (storage.output_dir / "charge_analysis.csv")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path = write_csv_with_lock_fallback(results_df, output_path)

    summary_path = output_path.with_name(f"{output_path.stem}_summary.csv")
    summary_path = write_csv_with_lock_fallback(summary_df, summary_path)

    total_signals = int(len(results_df))
    total_sequences = int(results_df["charge_sequence"].sum()) if not results_df.empty else 0
    total_charges = int(results_df["Charge"].sum()) if not results_df.empty else 0

    print(f"Scanned files: {len(files)}")
    print(f"Signals: {total_signals}")
    print(f"Charge sequences: {total_sequences}")
    print(f"Charge >= {abs(float(args.charge_min_pct)):.6f}: {total_charges}")
    print(f"Results CSV: {output_path}")
    print(f"Summary CSV: {summary_path}")
    if not summary_df.empty:
        display = summary_df.sort_values(["charges", "charge_sequences"], ascending=False)
        print(display.to_string(index=False))


if __name__ == "__main__":
    main()
