from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hb102.constants import DEFAULT_BUY_LOSE, DEFAULT_BUY_WIN
from hb102.storage import AppStorage


PRIMARY_TARGET = 0.0050
TARGET_CONFIGS = [
    ("same_lot_original_win_target", float(DEFAULT_BUY_WIN), 1.0),
    ("same_lot_1R_target", abs(float(DEFAULT_BUY_LOSE)), 1.0),
    ("same_lot_charge_target", PRIMARY_TARGET, 1.0),
    ("double_lot_original_win_target", float(DEFAULT_BUY_WIN), 2.0),
]


def load_trades(storage: AppStorage) -> pd.DataFrame:
    path = storage.output_dir / "charge_strategy_trades.csv"
    if not path.exists():
        raise FileNotFoundError(f"Run tools/analyze_charge_strategy.py first: {path}")

    frame = pd.read_csv(path)
    for column in ["Charge % After Trigger Bar", "bars_to_second_loss", "bars_charge_zone_to_second_loss"]:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame["signal_time_dt"] = pd.to_datetime(frame["signal_time"], errors="coerce")
    return frame.sort_values("signal_time_dt").reset_index(drop=True)


def load_markets(frame: pd.DataFrame, storage: AppStorage) -> dict[str, tuple[pd.DataFrame, dict[pd.Timestamp, int]]]:
    markets: dict[str, tuple[pd.DataFrame, dict[pd.Timestamp, int]]] = {}
    for symbol, rows in frame.groupby("symbol"):
        timeframe = str(rows["timeframe"].iloc[0])
        path = storage.symbol_dir / f"{symbol}_{timeframe}.parquet"
        if not path.exists():
            continue
        market = pd.read_parquet(path, columns=["open_time", "high", "low"])
        market["open_time"] = pd.to_datetime(market["open_time"], errors="coerce")
        by_time = {pd.Timestamp(value): idx for idx, value in enumerate(market["open_time"]) if pd.notna(value)}
        markets[str(symbol)] = (market, by_time)
    return markets


def scan_recovery(
    row: pd.Series,
    markets: dict[str, tuple[pd.DataFrame, dict[pd.Timestamp, int]]],
    target: float,
    stop: float,
) -> str:
    pack = markets.get(str(row["symbol"]))
    if pack is None:
        return "missing"

    market, by_time = pack
    breakeven_time = pd.to_datetime(row["breakeven_time"], errors="coerce")
    if pd.isna(breakeven_time):
        return "missing"

    breakeven_idx = by_time.get(pd.Timestamp(breakeven_time))
    if breakeven_idx is None or breakeven_idx + 1 >= len(market):
        return "missing"

    highs = pd.to_numeric(market["high"], errors="coerce").to_numpy(dtype=float)
    lows = pd.to_numeric(market["low"], errors="coerce").to_numpy(dtype=float)
    entry = float(row["entry_price"])
    side = str(row["side"]).upper()

    # Recovery is the original signal direction, opened after the continuation stop is touched.
    if side == "BUY":
        take_profit = entry * (1.0 + target)
        stop_loss = entry * (1.0 - stop)
        for idx in range(breakeven_idx + 1, len(market)):
            hit_target = bool(np.isfinite(highs[idx]) and highs[idx] >= take_profit)
            hit_stop = bool(np.isfinite(lows[idx]) and lows[idx] <= stop_loss)
            if hit_target and hit_stop:
                return "loss"
            if hit_target:
                return "win"
            if hit_stop:
                return "loss"
    else:
        take_profit = entry * (1.0 - target)
        stop_loss = entry * (1.0 + stop)
        for idx in range(breakeven_idx + 1, len(market)):
            hit_target = bool(np.isfinite(lows[idx]) and lows[idx] <= take_profit)
            hit_stop = bool(np.isfinite(highs[idx]) and highs[idx] >= stop_loss)
            if hit_target and hit_stop:
                return "loss"
            if hit_target:
                return "win"
            if hit_stop:
                return "loss"

    return "missing"


def evaluate_subset(
    subset_name: str,
    subset: pd.DataFrame,
    markets: dict[str, tuple[pd.DataFrame, dict[pd.Timestamp, int]]],
) -> list[dict[str, object]]:
    stop = abs(float(DEFAULT_BUY_LOSE))
    primary_wins_mask = subset["Charge % After Trigger Bar"].fillna(0.0) >= PRIMARY_TARGET
    primary_wins = int(primary_wins_mask.sum())
    primary_losses = int(len(subset) - primary_wins)
    rows: list[dict[str, object]] = [
        {
            "subset": subset_name,
            "config": "primary_only",
            "trades": int(len(subset)),
            "primary_wins": primary_wins,
            "recovery_trades": 0,
            "recovery_wins": 0,
            "recovery_losses": 0,
            "recovery_missing": 0,
            "total_successes": primary_wins,
            "success_rate": primary_wins / len(subset) if len(subset) else 0.0,
            "expectancy": (primary_wins * PRIMARY_TARGET - primary_losses * stop) / len(subset) if len(subset) else 0.0,
            "max_loss_if_recovery_loses": -stop,
        }
    ]

    losers = subset.loc[~primary_wins_mask].copy()
    for config_name, recovery_target, lot_multiplier in TARGET_CONFIGS:
        outcomes = [scan_recovery(row, markets, recovery_target, stop) for _, row in losers.iterrows()]
        recovery_wins = sum(outcome == "win" for outcome in outcomes)
        recovery_losses = sum(outcome == "loss" for outcome in outcomes)
        recovery_missing = len(outcomes) - recovery_wins - recovery_losses

        pnl = primary_wins * PRIMARY_TARGET
        pnl += recovery_wins * (-stop + lot_multiplier * recovery_target)
        pnl += recovery_losses * (-stop - lot_multiplier * stop)
        pnl += recovery_missing * (-stop)

        total_successes = primary_wins + recovery_wins
        rows.append(
            {
                "subset": subset_name,
                "config": config_name,
                "trades": int(len(subset)),
                "primary_wins": primary_wins,
                "recovery_trades": int(len(losers)),
                "recovery_wins": int(recovery_wins),
                "recovery_losses": int(recovery_losses),
                "recovery_missing": int(recovery_missing),
                "total_successes": int(total_successes),
                "success_rate": total_successes / len(subset) if len(subset) else 0.0,
                "expectancy": pnl / len(subset) if len(subset) else 0.0,
                "max_loss_if_recovery_loses": -stop - lot_multiplier * stop,
            }
        )
    return rows


def time_split_fast6(
    frame: pd.DataFrame,
    markets: dict[str, tuple[pd.DataFrame, dict[pd.Timestamp, int]]],
) -> pd.DataFrame:
    fast6 = frame.loc[(frame["charge_sequence"] == True) & (frame["bars_to_second_loss"] <= 6)].copy()
    fast6 = fast6.sort_values("signal_time_dt").reset_index(drop=True)
    periods = {
        "all": fast6,
        "first70": fast6.iloc[: int(len(fast6) * 0.7)],
        "last30": fast6.iloc[int(len(fast6) * 0.7) :],
        "last20": fast6.iloc[int(len(fast6) * 0.8) :],
    }

    rows: list[dict[str, object]] = []
    for period, subset in periods.items():
        for row in evaluate_subset(period, subset, markets):
            row.pop("subset", None)
            rows.append({"period": period, **row})
    return pd.DataFrame(rows)


def main() -> None:
    storage = AppStorage(ROOT)
    settings = storage.load_settings()
    storage.set_active_settings(settings)

    frame = load_trades(storage)
    markets = load_markets(frame, storage)

    subsets = {
        "all_charge": frame.loc[frame["charge_sequence"] == True].copy(),
        "fast6": frame.loc[(frame["charge_sequence"] == True) & (frame["bars_to_second_loss"] <= 6)].copy(),
        "zone1": frame.loc[(frame["charge_sequence"] == True) & (frame["bars_charge_zone_to_second_loss"] <= 1)].copy(),
    }

    rows: list[dict[str, object]] = []
    for subset_name, subset in subsets.items():
        rows.extend(evaluate_subset(subset_name, subset, markets))

    summary = pd.DataFrame(rows)
    split = time_split_fast6(frame, markets)

    summary_path = storage.output_dir / "charge_recovery_strategy_test.csv"
    split_path = storage.output_dir / "charge_recovery_fast6_time_split.csv"
    summary.to_csv(summary_path, index=False)
    split.to_csv(split_path, index=False)

    print(summary_path)
    print(summary.to_string(index=False))
    print()
    print(split_path)
    print(split.to_string(index=False))


if __name__ == "__main__":
    main()
