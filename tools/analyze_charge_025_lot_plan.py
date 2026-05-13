from __future__ import annotations

from pathlib import Path
import math
import sys

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hb102.constants import DEFAULT_BUY_LOSE, DEFAULT_BUY_WIN
from hb102.storage import AppStorage
from tools.analyze_charge_pattern_packs import attach_packs
from tools.analyze_charge_recovery import load_markets, load_trades, scan_recovery


LOSS_FRACTION = abs(float(DEFAULT_BUY_LOSE))
TARGET_FRACTION = float(DEFAULT_BUY_WIN)
MAX_LOTS = 20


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


def build_outcome_counts(frame: pd.DataFrame, markets: dict) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for name, mask in filter_masks(frame).items():
        subset = frame.loc[mask].copy()
        if subset.empty:
            continue

        charge_wins_mask = subset["Charge % After Trigger Bar"].fillna(0.0) >= TARGET_FRACTION
        charge_failures = subset.loc[~charge_wins_mask]
        recovery_outcomes = [scan_recovery(row, markets, TARGET_FRACTION, LOSS_FRACTION) for _, row in charge_failures.iterrows()]

        rows.append(
            {
                "filter": name,
                "trades": int(len(subset)),
                "charge_wins": int(charge_wins_mask.sum()),
                "charge_failures": int(len(charge_failures)),
                "recovery_wins": int(sum(outcome == "win" for outcome in recovery_outcomes)),
                "recovery_losses": int(sum(outcome == "loss" for outcome in recovery_outcomes)),
                "recovery_missing": int(sum(outcome not in {"win", "loss"} for outcome in recovery_outcomes)),
            }
        )
    return pd.DataFrame(rows)


def build_named_plans(counts: pd.DataFrame) -> pd.DataFrame:
    charge_lots_exact = LOSS_FRACTION / TARGET_FRACTION
    charge_lots_whole = math.ceil(charge_lots_exact)
    recovery_lots_exact = (LOSS_FRACTION + charge_lots_whole * LOSS_FRACTION) / TARGET_FRACTION
    recovery_lots_whole = math.ceil(recovery_lots_exact)

    plans = [
        ("1x_charge_1x_recovery", 1.0, 1.0),
        ("exact_breakeven_lots", charge_lots_exact, recovery_lots_exact),
        ("whole_order_cover_lots", float(charge_lots_whole), float(recovery_lots_whole)),
        ("2x_charge_no_recovery", 2.0, 0.0),
    ]
    return evaluate_plans(counts, plans)


def evaluate_plans(counts: pd.DataFrame, plans: list[tuple[str, float, float]]) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for _, result in counts.iterrows():
        trades = int(result["trades"])
        charge_wins = int(result["charge_wins"])
        charge_failures = int(result["charge_failures"])
        recovery_wins = int(result["recovery_wins"])
        recovery_losses = int(result["recovery_losses"])
        recovery_missing = int(result["recovery_missing"])

        for plan_name, charge_lots, recovery_lots in plans:
            net_if_charge_win = -LOSS_FRACTION + charge_lots * TARGET_FRACTION
            if recovery_lots > 0:
                net_if_recovery_win = -LOSS_FRACTION - charge_lots * LOSS_FRACTION + recovery_lots * TARGET_FRACTION
                net_if_full_fail = -LOSS_FRACTION - charge_lots * LOSS_FRACTION - recovery_lots * LOSS_FRACTION
                total_pl = (
                    charge_wins * net_if_charge_win
                    + recovery_wins * net_if_recovery_win
                    + recovery_losses * net_if_full_fail
                    + recovery_missing * (-LOSS_FRACTION - charge_lots * LOSS_FRACTION)
                )
                visible_success_rate = (charge_wins + recovery_wins) / trades if trades else 0.0
                full_fail_rate = recovery_losses / trades if trades else 0.0
            else:
                net_if_recovery_win = -LOSS_FRACTION - charge_lots * LOSS_FRACTION
                net_if_full_fail = net_if_recovery_win
                total_pl = charge_wins * net_if_charge_win + charge_failures * net_if_full_fail
                visible_success_rate = charge_wins / trades if trades else 0.0
                full_fail_rate = charge_failures / trades if trades else 0.0

            rows.append(
                {
                    "filter": result["filter"],
                    "plan": plan_name,
                    "trades": trades,
                    "charge_wins": charge_wins,
                    "charge_failures": charge_failures,
                    "recovery_wins": recovery_wins if recovery_lots > 0 else 0,
                    "recovery_losses": recovery_losses if recovery_lots > 0 else 0,
                    "charge_win_rate": charge_wins / trades if trades else 0.0,
                    "recovery_win_rate_on_charge_fail": recovery_wins / charge_failures if charge_failures else 0.0,
                    "visible_success_rate": visible_success_rate,
                    "charge_lots": charge_lots,
                    "recovery_lots": recovery_lots,
                    "net_if_charge_win": net_if_charge_win,
                    "net_if_recovery_win": net_if_recovery_win,
                    "net_if_full_fail": net_if_full_fail,
                    "avg_pl": total_pl / trades if trades else 0.0,
                    "avg_pl_pct": (total_pl / trades * 100.0) if trades else 0.0,
                    "full_fail_rate": full_fail_rate,
                }
            )
    return pd.DataFrame(rows)


def build_grid(counts: pd.DataFrame) -> pd.DataFrame:
    plans = [
        (f"{charge_lots}x_charge_{recovery_lots}x_recovery", float(charge_lots), float(recovery_lots))
        for charge_lots in range(1, MAX_LOTS + 1)
        for recovery_lots in range(0, MAX_LOTS + 1)
    ]
    return evaluate_plans(counts, plans)


def main() -> None:
    storage = AppStorage(ROOT)
    settings = storage.load_settings()
    storage.set_active_settings(settings)

    frame = attach_packs(load_trades(storage), storage)
    markets = load_markets(frame, storage)
    counts = build_outcome_counts(frame, markets)
    named_plans = build_named_plans(counts)
    grid = build_grid(counts)

    output_dir = storage.output_dir
    counts_path = output_dir / "charge_025_outcome_counts.csv"
    plan_path = output_dir / "charge_025_lot_plan_summary.csv"
    grid_path = output_dir / "charge_025_order_grid.csv"
    counts.to_csv(counts_path, index=False)
    named_plans.to_csv(plan_path, index=False)
    grid.to_csv(grid_path, index=False)

    print(counts_path)
    print(counts.to_string(index=False))
    print()
    print(plan_path)
    print(named_plans.to_string(index=False))
    print()
    print(grid_path)


if __name__ == "__main__":
    main()
