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


TARGET_EXTRA = 0.0050
STOP_FRACTION = abs(float(DEFAULT_BUY_LOSE))
PACK_COLUMNS = [f"Pack{i}" for i in range(1, 20)]
SUMMARY_PACK_COLUMNS = [f"Pack{i}" for i in range(2, 11)]


def load_charge_trades(storage: AppStorage) -> pd.DataFrame:
    path = storage.output_dir / "charge_strategy_trades.csv"
    if not path.exists():
        raise FileNotFoundError(f"Run tools/analyze_charge_strategy.py first: {path}")

    frame = pd.read_csv(path)
    for column in [
        "row_number",
        "Charge %",
        "Charge % After Trigger Bar",
        "bars_to_second_loss",
        "bars_charge_zone_to_second_loss",
    ]:
        if column in frame.columns:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame["signal_time_dt"] = pd.to_datetime(frame["signal_time"], errors="coerce")
    frame["successful_charge"] = frame["Charge % After Trigger Bar"].fillna(0.0) >= TARGET_EXTRA
    return frame


def attach_packs(frame: pd.DataFrame, storage: AppStorage) -> pd.DataFrame:
    pieces: list[pd.DataFrame] = []
    for symbol, subset in frame.groupby("symbol"):
        timeframe = str(subset["timeframe"].iloc[0])
        path = storage.symbol_dir / f"{symbol}_{timeframe}.parquet"
        if not path.exists():
            continue

        market = pd.read_parquet(path, columns=["1st", "Pattern", *PACK_COLUMNS])
        market["1st"] = pd.to_numeric(market["1st"], errors="coerce")
        merged = subset.merge(market, left_on="row_number", right_on="1st", how="left")
        pieces.append(merged)

    if not pieces:
        return frame.copy()

    output = pd.concat(pieces, ignore_index=True)
    for column in ["Pattern", *PACK_COLUMNS]:
        if column in output.columns:
            output[column] = output[column].fillna("").astype(str).map(lambda value: value.strip())
    return output.sort_values("signal_time_dt").reset_index(drop=True)


def expectancy(win_rate: float) -> float:
    return win_rate * TARGET_EXTRA - (1.0 - win_rate) * STOP_FRACTION


def summarize_period(prefix: str, subset: pd.DataFrame) -> dict[str, object]:
    trades = int(len(subset))
    wins = int(subset["successful_charge"].sum()) if trades else 0
    win_rate = wins / trades if trades else 0.0
    return {
        f"{prefix}_trades": trades,
        f"{prefix}_wins": wins,
        f"{prefix}_win_rate": win_rate,
        f"{prefix}_expectancy": expectancy(win_rate) if trades else 0.0,
    }


def split_summary(subset: pd.DataFrame) -> dict[str, object]:
    ordered = subset.sort_values("signal_time_dt").reset_index(drop=True)
    first70_cut = int(len(ordered) * 0.7)
    last20_cut = int(len(ordered) * 0.8)
    output: dict[str, object] = {}
    output.update(summarize_period("all", ordered))
    output.update(summarize_period("first70", ordered.iloc[:first70_cut]))
    output.update(summarize_period("last30", ordered.iloc[first70_cut:]))
    output.update(summarize_period("last20", ordered.iloc[last20_cut:]))
    return output


def build_summary(frame: pd.DataFrame) -> pd.DataFrame:
    modes = {
        "pack_only": pd.Series(True, index=frame.index),
        "fast6": frame["bars_to_second_loss"] <= 6,
        "zone1": frame["bars_charge_zone_to_second_loss"] <= 1,
    }

    rows: list[dict[str, object]] = []
    for mode, mask in modes.items():
        mode_frame = frame.loc[mask.fillna(False)].copy()
        for pack_column in SUMMARY_PACK_COLUMNS:
            if pack_column not in mode_frame.columns:
                continue
            for pack, subset in mode_frame.groupby(pack_column):
                pack_text = str(pack).strip()
                if not pack_text or len(subset) < 10:
                    continue
                rows.append({"mode": mode, "pack_column": pack_column, "pack": pack_text, **split_summary(subset)})

    summary = pd.DataFrame(rows)
    if summary.empty:
        return summary
    summary["edge_vs_all_expectancy"] = summary["all_expectancy"] - expectancy(float(frame["successful_charge"].mean()))
    return summary.sort_values(["all_expectancy", "all_trades"], ascending=[False, False]).reset_index(drop=True)


def build_candidates(summary: pd.DataFrame) -> pd.DataFrame:
    if summary.empty:
        return summary

    candidates = summary.loc[
        (summary["all_trades"] >= 30)
        & (summary["first70_trades"] >= 20)
        & (summary["last30_trades"] >= 8)
        & (summary["last20_trades"] >= 5)
        & (summary["first70_expectancy"] > 0)
        & (summary["last30_expectancy"] > 0)
        & (summary["last20_expectancy"] > 0)
    ].copy()

    candidates["robust_score"] = (
        candidates["last20_expectancy"] * 1000.0
        + candidates["last30_expectancy"] * 500.0
        + candidates["first70_expectancy"] * 250.0
        + candidates["all_expectancy"] * 250.0
        + np.log1p(candidates["all_trades"]) * 0.01
    )
    return candidates.sort_values(["robust_score", "all_trades"], ascending=[False, False]).reset_index(drop=True)


def main() -> None:
    storage = AppStorage(ROOT)
    settings = storage.load_settings()
    storage.set_active_settings(settings)

    base = load_charge_trades(storage)
    packed = attach_packs(base, storage)
    summary = build_summary(packed)
    candidates = build_candidates(summary)

    output_dir = storage.output_dir
    packed.to_csv(output_dir / "charge_pattern_pack_trades.csv", index=False)
    summary.to_csv(output_dir / "charge_pattern_pack_summary.csv", index=False)
    candidates.to_csv(output_dir / "charge_pattern_pack_candidates.csv", index=False)

    print(f"Target extra: {TARGET_EXTRA:.6f}")
    print(f"Stop fraction: {STOP_FRACTION:.6f}")
    print(f"Charge trades with packs: {len(packed)}")
    print()
    print("Top robust pattern-pack candidates")
    display_columns = [
        "mode",
        "pack_column",
        "pack",
        "all_trades",
        "all_win_rate",
        "all_expectancy",
        "first70_win_rate",
        "first70_expectancy",
        "last30_trades",
        "last30_win_rate",
        "last30_expectancy",
        "last20_trades",
        "last20_win_rate",
        "last20_expectancy",
        "robust_score",
    ]
    if candidates.empty:
        print("No candidates passed the robust filters.")
    else:
        print(candidates[display_columns].head(30).to_string(index=False))


if __name__ == "__main__":
    main()
