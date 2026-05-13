from __future__ import annotations

from pathlib import Path
import sys

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hb102.constants import DEFAULT_BUY_LOSE, DEFAULT_BUY_WIN
from hb102.storage import AppStorage
from tools.analyze_charge_pattern_packs import attach_packs
from tools.analyze_charge_recovery import PRIMARY_TARGET, load_markets, load_trades, scan_recovery


STOP_FRACTION = abs(float(DEFAULT_BUY_LOSE))
RECOVERY_TARGET = float(DEFAULT_BUY_WIN)


def evaluate_subset(name: str, subset: pd.DataFrame, markets: dict) -> dict[str, object]:
    primary_wins_mask = subset["Charge % After Trigger Bar"].fillna(0.0) >= PRIMARY_TARGET
    primary_wins = int(primary_wins_mask.sum())
    losers = subset.loc[~primary_wins_mask].copy()
    recovery_outcomes = [scan_recovery(row, markets, RECOVERY_TARGET, STOP_FRACTION) for _, row in losers.iterrows()]
    recovery_wins = sum(outcome == "win" for outcome in recovery_outcomes)
    recovery_losses = sum(outcome == "loss" for outcome in recovery_outcomes)
    recovery_missing = len(recovery_outcomes) - recovery_wins - recovery_losses

    net_if_charge_wins = PRIMARY_TARGET - STOP_FRACTION
    net_if_recovery_wins = -STOP_FRACTION - STOP_FRACTION + RECOVERY_TARGET
    net_if_full_fail = -STOP_FRACTION - STOP_FRACTION - STOP_FRACTION

    pnl = primary_wins * net_if_charge_wins
    pnl += recovery_wins * net_if_recovery_wins
    pnl += recovery_losses * net_if_full_fail
    pnl += recovery_missing * -STOP_FRACTION

    trades = int(len(subset))
    visible_successes = primary_wins + recovery_wins
    return {
        "name": name,
        "trades": trades,
        "charge_wins": primary_wins,
        "recovery_wins": int(recovery_wins),
        "full_fails": int(recovery_losses),
        "recovery_missing": int(recovery_missing),
        "visible_success_rate": visible_successes / trades if trades else 0.0,
        "net_positive_trades": primary_wins,
        "net_positive_rate": primary_wins / trades if trades else 0.0,
        "net_if_charge_wins": net_if_charge_wins,
        "net_if_recovery_wins": net_if_recovery_wins,
        "net_if_full_fail": net_if_full_fail,
        "combined_expectancy": pnl / trades if trades else 0.0,
        "combined_expectancy_pct": (pnl / trades * 100.0) if trades else 0.0,
        "total_pnl_fraction": pnl,
        "total_pnl_pct_units": pnl * 100.0,
    }


def main() -> None:
    storage = AppStorage(ROOT)
    settings = storage.load_settings()
    storage.set_active_settings(settings)

    frame = attach_packs(load_trades(storage), storage)
    markets = load_markets(frame, storage)

    summary_subsets = {
        "all_charge": frame.loc[frame["charge_sequence"] == True].copy(),
        "fast6": frame.loc[(frame["charge_sequence"] == True) & (frame["bars_to_second_loss"] <= 6)].copy(),
        "zone1": frame.loc[
            (frame["charge_sequence"] == True) & (frame["bars_charge_zone_to_second_loss"] <= 1)
        ].copy(),
    }
    summary = pd.DataFrame([evaluate_subset(name, subset, markets) for name, subset in summary_subsets.items()])

    fast6 = summary_subsets["fast6"].sort_values("signal_time_dt").reset_index(drop=True)
    split_subsets = {
        "all": fast6,
        "first70": fast6.iloc[: int(len(fast6) * 0.7)],
        "last30": fast6.iloc[int(len(fast6) * 0.7) :],
        "last20": fast6.iloc[int(len(fast6) * 0.8) :],
    }
    split = pd.DataFrame([evaluate_subset(name, subset, markets) for name, subset in split_subsets.items()])

    pack_subsets = {
        "fast6_pack2_In_In": frame.loc[
            (frame["charge_sequence"] == True)
            & (frame["bars_to_second_loss"] <= 6)
            & (frame["Pack2"] == "In < In")
        ].copy(),
        "fast6_pack5_Down_In": frame.loc[
            (frame["charge_sequence"] == True)
            & (frame["bars_to_second_loss"] <= 6)
            & (frame["Pack5"] == "In < In < React < Down < In")
        ].copy(),
        "pack5_Down_Stop": frame.loc[
            (frame["charge_sequence"] == True) & (frame["Pack5"] == "In < In < React < Down < Stop")
        ].copy(),
    }
    pack_filters = pd.DataFrame([evaluate_subset(name, subset, markets) for name, subset in pack_subsets.items()])

    output_dir = storage.output_dir
    summary_path = output_dir / "charge_strategy_a_stop_combo.csv"
    split_path = output_dir / "charge_strategy_a_stop_combo_fast6_split.csv"
    pack_path = output_dir / "charge_strategy_a_stop_combo_pack_filters.csv"
    summary.to_csv(summary_path, index=False)
    split.to_csv(split_path, index=False)
    pack_filters.to_csv(pack_path, index=False)

    print(summary_path)
    print(summary.to_string(index=False))
    print()
    print(split_path)
    print(split.to_string(index=False))
    print()
    print(pack_path)
    print(pack_filters.to_string(index=False))


if __name__ == "__main__":
    main()
