from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hb102.constants import DEFAULT_BUY_LOSE
from hb102.storage import AppStorage


TARGETS = [0.0010, 0.0015, 0.0020, 0.0025, 0.0030, 0.0035, 0.0040, 0.0050, 0.0075, 0.0100, 0.0150, 0.0200]
GAP_FILTERS = [None, 0.00025, 0.00050, 0.00075, 0.00100, 0.00150, 0.00200]
BARS_FILTERS = [None, 6, 12, 24, 48, 96]


def load_charge_results(storage: AppStorage) -> pd.DataFrame:
    path = storage.output_dir / "charge_analysis_all_built.csv"
    if not path.exists():
        raise FileNotFoundError(f"Run tools/analyze_charge.py first: {path}")
    frame = pd.read_csv(path)
    frame = frame.loc[frame["charge_sequence"] == True].copy()
    numeric_cols = [
        "Charge %",
        "Charge Zone Breakeven Gap %",
        "bars_to_first_loss",
        "bars_to_charge_zone",
        "bars_to_second_loss",
        "bars_charge_zone_to_second_loss",
    ]
    for column in numeric_cols:
        if column in frame.columns:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
    if "bars_charge_zone_to_second_loss" not in frame.columns:
        frame["bars_charge_zone_to_second_loss"] = frame["bars_to_second_loss"] - frame["bars_to_charge_zone"]
    return frame


def add_after_trigger_charge_pct(frame: pd.DataFrame, storage: AppStorage) -> pd.DataFrame:
    output = frame.copy()
    output["Charge % After Trigger Bar"] = np.nan

    for symbol, rows in output.groupby("symbol"):
        timeframe = str(rows["timeframe"].iloc[0])
        path = storage.symbol_dir / f"{symbol}_{timeframe}.parquet"
        if not path.exists():
            continue
        market = pd.read_parquet(path, columns=["open_time", "high", "low"])
        market["open_time"] = pd.to_datetime(market["open_time"], errors="coerce")
        highs = pd.to_numeric(market["high"], errors="coerce").to_numpy(dtype=float)
        lows = pd.to_numeric(market["low"], errors="coerce").to_numpy(dtype=float)
        by_time = {pd.Timestamp(value): idx for idx, value in enumerate(market["open_time"]) if pd.notna(value)}

        for index, row in rows.iterrows():
            second_time = pd.to_datetime(row["second_loss_time"], errors="coerce")
            breakeven_time = pd.to_datetime(row["breakeven_time"], errors="coerce")
            second_idx = by_time.get(pd.Timestamp(second_time)) if pd.notna(second_time) else None
            if second_idx is None:
                continue
            start_idx = second_idx + 1
            end_idx = by_time.get(pd.Timestamp(breakeven_time), len(market)) if pd.notna(breakeven_time) else len(market)
            if end_idx <= start_idx:
                output.loc[index, "Charge % After Trigger Bar"] = 0.0
                continue

            entry = float(row["entry_price"])
            lose = float(row["lose_price"])
            if str(row["side"]).upper() == "BUY":
                worst = float(np.nanmin(lows[start_idx:end_idx]))
                extra = max(0.0, (lose - worst) / entry)
            else:
                worst = float(np.nanmax(highs[start_idx:end_idx]))
                extra = max(0.0, (worst - lose) / entry)
            output.loc[index, "Charge % After Trigger Bar"] = extra

    return output


def expectancy_table(frame: pd.DataFrame, metric: str, stop_fraction: float) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for target in TARGETS:
        values = pd.to_numeric(frame[metric], errors="coerce").fillna(0.0)
        wins = values >= target
        win_rate = float(wins.mean()) if len(wins) else 0.0
        expectancy = win_rate * target - (1.0 - win_rate) * stop_fraction
        rows.append(
            {
                "metric": metric,
                "target_extra": target,
                "trades": int(len(frame)),
                "wins": int(wins.sum()),
                "win_rate": win_rate,
                "stop": stop_fraction,
                "expectancy": expectancy,
                "expectancy_per_1000": expectancy * 1000.0,
            }
        )
    return pd.DataFrame(rows)


def filtered_expectancy(frame: pd.DataFrame, target: float, metric: str, stop_fraction: float) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for gap_filter in GAP_FILTERS:
        for bars_filter in BARS_FILTERS:
            subset = frame.copy()
            if gap_filter is not None:
                subset = subset.loc[subset["Charge Zone Breakeven Gap %"] <= gap_filter]
            if bars_filter is not None:
                subset = subset.loc[subset["bars_to_second_loss"] <= bars_filter]
            if len(subset) < 25:
                continue
            values = pd.to_numeric(subset[metric], errors="coerce").fillna(0.0)
            wins = values >= target
            win_rate = float(wins.mean())
            expectancy = win_rate * target - (1.0 - win_rate) * stop_fraction
            rows.append(
                {
                    "target_extra": target,
                    "metric": metric,
                    "max_breakeven_gap": "" if gap_filter is None else gap_filter,
                    "max_bars_to_second_loss": "" if bars_filter is None else bars_filter,
                    "trades": int(len(subset)),
                    "wins": int(wins.sum()),
                    "win_rate": win_rate,
                    "expectancy": expectancy,
                    "expectancy_per_1000": expectancy * 1000.0,
                }
            )
    return pd.DataFrame(rows).sort_values(["expectancy", "trades"], ascending=[False, False])


def symbol_side_table(frame: pd.DataFrame, target: float, metric: str, stop_fraction: float) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for (symbol, side), subset in frame.groupby(["symbol", "side"]):
        if len(subset) < 10:
            continue
        values = pd.to_numeric(subset[metric], errors="coerce").fillna(0.0)
        wins = values >= target
        win_rate = float(wins.mean())
        expectancy = win_rate * target - (1.0 - win_rate) * stop_fraction
        rows.append(
            {
                "symbol": symbol,
                "side": side,
                "target_extra": target,
                "trades": int(len(subset)),
                "wins": int(wins.sum()),
                "win_rate": win_rate,
                "expectancy": expectancy,
                "expectancy_per_1000": expectancy * 1000.0,
                "median_breakeven_gap": float(subset["Charge Zone Breakeven Gap %"].median()),
                "median_bars_to_second_loss": float(subset["bars_to_second_loss"].median()),
            }
        )
    return pd.DataFrame(rows).sort_values(["expectancy", "trades"], ascending=[False, False])


def main() -> None:
    storage = AppStorage(ROOT)
    settings = storage.load_settings()
    storage.set_active_settings(settings)
    stop_fraction = abs(float(DEFAULT_BUY_LOSE))

    frame = load_charge_results(storage)
    frame = add_after_trigger_charge_pct(frame, storage)

    output_dir = storage.output_dir
    frame.to_csv(output_dir / "charge_strategy_trades.csv", index=False)

    optimistic = expectancy_table(frame, "Charge %", stop_fraction)
    conservative = expectancy_table(frame, "Charge % After Trigger Bar", stop_fraction)
    expectancy = pd.concat([optimistic, conservative], ignore_index=True)
    expectancy.to_csv(output_dir / "charge_strategy_expectancy.csv", index=False)

    filtered = pd.concat(
        [
            filtered_expectancy(frame, 0.0035, "Charge % After Trigger Bar", stop_fraction),
            filtered_expectancy(frame, 0.0040, "Charge % After Trigger Bar", stop_fraction),
            filtered_expectancy(frame, 0.0050, "Charge % After Trigger Bar", stop_fraction),
        ],
        ignore_index=True,
    )
    filtered.to_csv(output_dir / "charge_strategy_filtered.csv", index=False)

    symbol_side = pd.concat(
        [
            symbol_side_table(frame, 0.0035, "Charge % After Trigger Bar", stop_fraction),
            symbol_side_table(frame, 0.0040, "Charge % After Trigger Bar", stop_fraction),
            symbol_side_table(frame, 0.0050, "Charge % After Trigger Bar", stop_fraction),
        ],
        ignore_index=True,
    )
    symbol_side.to_csv(output_dir / "charge_strategy_symbol_side.csv", index=False)

    print(f"Valid charge-sequence trades: {len(frame)}")
    print(f"Stop fraction: {stop_fraction:.6f}")
    print("\nExpectancy by target")
    print(expectancy.to_string(index=False))
    print("\nBest filtered rules, conservative after trigger bar")
    print(filtered.head(20).to_string(index=False))
    print("\nBest symbol/side rules, conservative after trigger bar")
    print(symbol_side.head(20).to_string(index=False))


if __name__ == "__main__":
    main()
