from __future__ import annotations

from pathlib import Path
import math
import sys

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hb102.constants import DEFAULT_BUY_LOSE, DEFAULT_BUY_WIN
from hb102.storage import AppStorage
from tools.analyze_charge_pattern_packs import attach_packs
from tools.analyze_charge_recovery import load_markets, load_trades


STRATEGY_A_LOSS = abs(float(DEFAULT_BUY_LOSE))
STRATEGY_A_WIN = float(DEFAULT_BUY_WIN)
TARGETS = [0.0025, 0.0035, 0.0040, 0.0050, 0.0075, 0.0100]
STOP_MODES = ["breakeven", "sl_0.50", "strategy_a_win"]


def filter_masks(frame: pd.DataFrame) -> dict[str, pd.Series]:
    sequence = frame["charge_sequence"] == True
    return {
        "all_charge": sequence,
        "fast6": sequence & (frame["bars_to_second_loss"] <= 6),
        "fast6_pack2_In_In": sequence & (frame["bars_to_second_loss"] <= 6) & (frame["Pack2"] == "In < In"),
        "fast6_pack5_Down_In": sequence
        & (frame["bars_to_second_loss"] <= 6)
        & (frame["Pack5"] == "In < In < React < Down < In"),
        "pack5_Down_Stop": sequence & (frame["Pack5"] == "In < In < React < Down < Stop"),
    }


def charge_stop_price(row: pd.Series, stop_mode: str) -> float:
    original_entry = float(row["entry_price"])
    charge_entry = float(row["lose_price"])
    side = str(row["side"]).upper()

    if stop_mode == "breakeven":
        return original_entry
    if stop_mode == "sl_0.50":
        return charge_entry * (1.0 + 0.0050) if side == "BUY" else charge_entry * (1.0 - 0.0050)
    if stop_mode == "strategy_a_win":
        return original_entry * (1.0 + STRATEGY_A_WIN) if side == "BUY" else original_entry * (1.0 - STRATEGY_A_WIN)
    raise ValueError(f"Unsupported stop mode: {stop_mode}")


def charge_leg_levels(row: pd.Series, target_extra: float, stop_mode: str) -> dict[str, float | str]:
    original_entry = float(row["entry_price"])
    charge_entry = float(row["lose_price"])
    original_side = str(row["side"]).upper()
    charge_side = "SELL" if original_side == "BUY" else "BUY"
    stop_price = charge_stop_price(row, stop_mode)

    if charge_side == "SELL":
        target_price = charge_entry * (1.0 - target_extra)
        stop_distance = max(0.0, (stop_price - charge_entry) / charge_entry)
        target_pl_original_entry = max(0.0, (charge_entry - target_price) / original_entry)
        stop_distance_original_entry = max(0.0, (stop_price - charge_entry) / original_entry)
    else:
        target_price = charge_entry * (1.0 + target_extra)
        stop_distance = max(0.0, (charge_entry - stop_price) / charge_entry)
        target_pl_original_entry = max(0.0, (target_price - charge_entry) / original_entry)
        stop_distance_original_entry = max(0.0, (charge_entry - stop_price) / original_entry)

    return {
        "charge_side": charge_side,
        "target_price": target_price,
        "stop_price": stop_price,
        "stop_distance": stop_distance,
        "target_pl_original_entry": target_pl_original_entry,
        "stop_distance_original_entry": stop_distance_original_entry,
    }


def scan_charge(
    row: pd.Series,
    markets: dict[str, tuple[pd.DataFrame, dict[pd.Timestamp, int]]],
    target_extra: float,
    stop_mode: str,
) -> tuple[str, float, float, float]:
    pack = markets.get(str(row["symbol"]))
    if pack is None:
        return "missing", np.nan, np.nan, np.nan

    market, by_time = pack
    second_time = pd.to_datetime(row["second_loss_time"], errors="coerce")
    if pd.isna(second_time):
        return "missing", np.nan, np.nan, np.nan

    second_idx = by_time.get(pd.Timestamp(second_time))
    if second_idx is None or second_idx + 1 >= len(market):
        return "missing", np.nan, np.nan, np.nan

    highs = pd.to_numeric(market["high"], errors="coerce").to_numpy(dtype=float)
    lows = pd.to_numeric(market["low"], errors="coerce").to_numpy(dtype=float)
    charge_entry = float(row["lose_price"])
    side = str(row["side"]).upper()
    levels = charge_leg_levels(row, target_extra, stop_mode)
    stop_price = float(levels["stop_price"])
    target_price = float(levels["target_price"])
    stop_distance = float(levels["stop_distance"])
    target_pl_original_entry = float(levels["target_pl_original_entry"])
    stop_distance_original_entry = float(levels["stop_distance_original_entry"])

    if side == "BUY":
        # Original BUY failed, so Charge continuation is SELL.
        for idx in range(second_idx + 1, len(market)):
            hit_target = bool(np.isfinite(lows[idx]) and lows[idx] <= target_price)
            hit_stop = bool(np.isfinite(highs[idx]) and highs[idx] >= stop_price)
            if hit_target and hit_stop:
                return "loss", stop_distance, target_pl_original_entry, stop_distance_original_entry
            if hit_target:
                return "win", stop_distance, target_pl_original_entry, stop_distance_original_entry
            if hit_stop:
                return "loss", stop_distance, target_pl_original_entry, stop_distance_original_entry
    else:
        # Original SELL failed, so Charge continuation is BUY.
        for idx in range(second_idx + 1, len(market)):
            hit_target = bool(np.isfinite(highs[idx]) and highs[idx] >= target_price)
            hit_stop = bool(np.isfinite(lows[idx]) and lows[idx] <= stop_price)
            if hit_target and hit_stop:
                return "loss", stop_distance, target_pl_original_entry, stop_distance_original_entry
            if hit_target:
                return "win", stop_distance, target_pl_original_entry, stop_distance_original_entry
            if hit_stop:
                return "loss", stop_distance, target_pl_original_entry, stop_distance_original_entry

    return "missing", stop_distance, target_pl_original_entry, stop_distance_original_entry


def build_summary(frame: pd.DataFrame, markets: dict[str, tuple[pd.DataFrame, dict[pd.Timestamp, int]]]) -> pd.DataFrame:
    masks = filter_masks(frame)
    rows: list[dict[str, object]] = []

    for stop_mode in STOP_MODES:
        for target in TARGETS:
            outcomes: dict[int, tuple[str, float, float, float]] = {
                idx: scan_charge(row, markets, target, stop_mode) for idx, row in frame.iterrows()
            }
            for filter_name, mask in masks.items():
                indices = list(frame.index[mask])
                if not indices:
                    continue
                results = [outcomes[idx][0] for idx in indices]
                stops = [outcomes[idx][1] for idx in indices]
                target_pls_original_entry = [outcomes[idx][2] for idx in indices]
                stops_original_entry = [outcomes[idx][3] for idx in indices]
                trades = len(indices)
                wins = sum(result == "win" for result in results)
                losses = sum(result == "loss" for result in results)
                missing = trades - wins - losses
                avg_stop = float(np.nanmean([value for value in stops if np.isfinite(value)]))
                avg_target_original_entry = float(
                    np.nanmean([value for value in target_pls_original_entry if np.isfinite(value)])
                )
                avg_stop_original_entry = float(
                    np.nanmean([value for value in stops_original_entry if np.isfinite(value)])
                )
                charge_edge_original_entry = (
                    sum(
                        float(target_pls_original_entry[offset])
                        for offset, result in enumerate(results)
                        if result == "win" and np.isfinite(target_pls_original_entry[offset])
                    )
                    - sum(
                        float(stops_original_entry[offset])
                        for offset, result in enumerate(results)
                        if result == "loss" and np.isfinite(stops_original_entry[offset])
                    )
                ) / trades if trades else 0.0
                charge_edge = (wins * target - losses * avg_stop) / trades if trades else 0.0
                rows.append(
                    {
                        "filter": filter_name,
                        "target_extra": target,
                        "target_extra_basis": "charge_entry_price",
                        "stop_mode": stop_mode,
                        "trades": trades,
                        "wins": wins,
                        "losses": losses,
                        "missing": missing,
                        "win_rate": wins / trades if trades else 0.0,
                        "avg_charge_stop_distance": avg_stop,
                        "charge_leg_avg_pl": charge_edge,
                        "chain_avg_pl": -STRATEGY_A_LOSS + charge_edge,
                        "chain_avg_pl_pct": (-STRATEGY_A_LOSS + charge_edge) * 100.0,
                        "net_if_win": -STRATEGY_A_LOSS + target,
                        "net_if_loss": -STRATEGY_A_LOSS - avg_stop,
                        "pl_basis": "original_entry_price",
                        "avg_charge_target_original_entry_basis": avg_target_original_entry,
                        "avg_charge_stop_original_entry_basis": avg_stop_original_entry,
                        "charge_leg_avg_pl_original_entry_basis": charge_edge_original_entry,
                        "chain_avg_pl_original_entry_basis": -STRATEGY_A_LOSS + charge_edge_original_entry,
                        "chain_avg_pl_pct_original_entry_basis": (-STRATEGY_A_LOSS + charge_edge_original_entry)
                        * 100.0,
                        "net_if_win_original_entry_basis": -STRATEGY_A_LOSS + avg_target_original_entry,
                        "net_if_loss_original_entry_basis": -STRATEGY_A_LOSS - avg_stop_original_entry,
                    }
                )
    return pd.DataFrame(rows)


def build_min_lots(summary: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for _, result in summary.iterrows():
        edge = float(result["charge_leg_avg_pl"])
        edge_original_entry = float(result["charge_leg_avg_pl_original_entry_basis"])
        edge_positive = bool(np.isfinite(edge) and edge > 0.0)
        edge_original_entry_positive = bool(np.isfinite(edge_original_entry) and edge_original_entry > 0.0)
        if not edge_positive and not edge_original_entry_positive:
            continue
        min_lots = math.floor(STRATEGY_A_LOSS / edge) + 1 if edge_positive else np.nan
        min_lots_original_entry = (
            math.floor(STRATEGY_A_LOSS / edge_original_entry) + 1 if edge_original_entry_positive else np.nan
        )
        rows.append(
            {
                "filter": result["filter"],
                "target_extra": result["target_extra"],
                "target_extra_basis": result["target_extra_basis"],
                "stop_mode": result["stop_mode"],
                "trades": result["trades"],
                "win_rate": result["win_rate"],
                "charge_edge_per_1x": edge,
                "min_charge_lots_positive_chain": min_lots,
                "avg_chain_pl_at_min_lots": -STRATEGY_A_LOSS + min_lots * edge,
                "avg_chain_pl_at_min_lots_pct": (-STRATEGY_A_LOSS + min_lots * edge) * 100.0,
                "net_if_win_at_min_lots": -STRATEGY_A_LOSS + min_lots * float(result["target_extra"]),
                "net_if_loss_at_min_lots": -STRATEGY_A_LOSS
                - min_lots * float(result["avg_charge_stop_distance"]),
                "pl_basis": result["pl_basis"],
                "charge_edge_per_1x_original_entry_basis": edge_original_entry,
                "min_charge_lots_positive_chain_original_entry_basis": min_lots_original_entry,
                "avg_chain_pl_at_min_lots_original_entry_basis": -STRATEGY_A_LOSS
                + min_lots_original_entry * edge_original_entry,
                "avg_chain_pl_at_min_lots_pct_original_entry_basis": (
                    -STRATEGY_A_LOSS + min_lots_original_entry * edge_original_entry
                )
                * 100.0,
                "net_if_win_at_min_lots_original_entry_basis": -STRATEGY_A_LOSS
                + min_lots_original_entry * float(result["avg_charge_target_original_entry_basis"]),
                "net_if_loss_at_min_lots_original_entry_basis": -STRATEGY_A_LOSS
                - min_lots_original_entry * float(result["avg_charge_stop_original_entry_basis"]),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    storage = AppStorage(ROOT)
    settings = storage.load_settings()
    storage.set_active_settings(settings)

    frame = attach_packs(load_trades(storage), storage)
    markets = load_markets(frame, storage)
    summary = build_summary(frame, markets)
    min_lots = build_min_lots(summary)

    summary_path = storage.output_dir / "charge_stop_variant_summary.csv"
    min_lots_path = storage.output_dir / "charge_stop_variant_min_lots.csv"
    summary.to_csv(summary_path, index=False)
    min_lots.to_csv(min_lots_path, index=False)

    print(summary_path)
    print(min_lots_path)
    print(min_lots.sort_values(["min_charge_lots_positive_chain", "net_if_loss_at_min_lots"], ascending=[True, False]).head(30).to_string(index=False))


if __name__ == "__main__":
    main()
