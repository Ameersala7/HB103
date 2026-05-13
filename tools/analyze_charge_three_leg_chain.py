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
from tools.analyze_charge_recovery import load_markets, load_trades, scan_recovery


STOP_FRACTION = abs(float(DEFAULT_BUY_LOSE))
CHARGE_TARGET = STOP_FRACTION
RECOVERY_TARGET = float(DEFAULT_BUY_WIN)


def evaluate_chain(name: str, subset: pd.DataFrame, markets: dict) -> tuple[dict[str, object], pd.DataFrame]:
    strategy_a_pl = -STOP_FRACTION
    charge_wins_mask = subset["Charge % After Trigger Bar"].fillna(0.0) >= CHARGE_TARGET
    recovery_outcomes = {
        idx: scan_recovery(row, markets, RECOVERY_TARGET, STOP_FRACTION)
        for idx, row in subset.loc[~charge_wins_mask].iterrows()
    }

    charge_pls: list[float] = []
    recovery_pls: list[float] = []
    net_pls: list[float] = []
    outcomes: list[str] = []

    for idx, _row in subset.iterrows():
        if bool(charge_wins_mask.loc[idx]):
            charge_pl = CHARGE_TARGET
            recovery_pl = 0.0
            outcome = "charge_win_total_breakeven"
        else:
            charge_pl = -STOP_FRACTION
            recovery_outcome = recovery_outcomes.get(idx, "missing")
            if recovery_outcome == "win":
                recovery_pl = RECOVERY_TARGET
                outcome = "recovery_win_net_loss"
            elif recovery_outcome == "loss":
                recovery_pl = -STOP_FRACTION
                outcome = "full_fail"
            else:
                recovery_pl = 0.0
                outcome = "recovery_missing"

        net_pl = strategy_a_pl + charge_pl + recovery_pl
        charge_pls.append(charge_pl)
        recovery_pls.append(recovery_pl)
        net_pls.append(net_pl)
        outcomes.append(outcome)

    trades = int(len(subset))
    charge_wins = int(charge_wins_mask.sum())
    charge_losses = trades - charge_wins
    recovery_wins = outcomes.count("recovery_win_net_loss")
    recovery_losses = outcomes.count("full_fail")
    recovery_missing = outcomes.count("recovery_missing")

    summary = {
        "filter": name,
        "trades": trades,
        "strategy_a_pl_each": strategy_a_pl,
        "strategy_a_total_pl": strategy_a_pl * trades,
        "charge_tp": CHARGE_TARGET,
        "charge_sl": -STOP_FRACTION,
        "charge_wins": charge_wins,
        "charge_losses": charge_losses,
        "charge_win_rate": charge_wins / trades if trades else 0.0,
        "charge_leg_avg_pl": sum(charge_pls) / trades if trades else 0.0,
        "recovery_target": RECOVERY_TARGET,
        "recovery_stop": -STOP_FRACTION,
        "recovery_trades": charge_losses,
        "recovery_wins": recovery_wins,
        "recovery_losses": recovery_losses,
        "recovery_missing": recovery_missing,
        "recovery_win_rate_on_charge_losses": recovery_wins / charge_losses if charge_losses else 0.0,
        "recovery_leg_avg_pl": sum(recovery_pls) / trades if trades else 0.0,
        "net_breakeven_trades": charge_wins,
        "net_loss_after_recovery_win": recovery_wins,
        "net_full_fail": recovery_losses,
        "net_positive_trades": sum(value > 0 for value in net_pls),
        "net_breakeven_or_better_rate": sum(value >= 0 for value in net_pls) / trades if trades else 0.0,
        "net_avg_pl": sum(net_pls) / trades if trades else 0.0,
        "net_avg_pl_pct": (sum(net_pls) / trades * 100.0) if trades else 0.0,
        "net_total_pl": sum(net_pls),
        "net_total_pl_pct_units": sum(net_pls) * 100.0,
        "net_if_charge_wins": -STOP_FRACTION + CHARGE_TARGET,
        "net_if_recovery_wins": -STOP_FRACTION - STOP_FRACTION + RECOVERY_TARGET,
        "net_if_full_fail": -STOP_FRACTION - STOP_FRACTION - STOP_FRACTION,
    }

    trade_columns = [
        "symbol",
        "timeframe",
        "row_number",
        "signal_time",
        "side",
        "entry_price",
        "second_loss_time",
        "breakeven_time",
        "Charge % After Trigger Bar",
        "Pack2",
        "Pack5",
    ]
    trades_frame = subset[[column for column in trade_columns if column in subset.columns]].copy()
    trades_frame["filter"] = name
    trades_frame["strategy_a_pl"] = strategy_a_pl
    trades_frame["charge_pl"] = charge_pls
    trades_frame["recovery_pl"] = recovery_pls
    trades_frame["net_pl"] = net_pls
    trades_frame["chain_outcome"] = outcomes
    return summary, trades_frame


def main() -> None:
    storage = AppStorage(ROOT)
    settings = storage.load_settings()
    storage.set_active_settings(settings)

    frame = attach_packs(load_trades(storage), storage)
    markets = load_markets(frame, storage)

    filters = {
        "all_charge": frame["charge_sequence"] == True,
        "fast6": (frame["charge_sequence"] == True) & (frame["bars_to_second_loss"] <= 6),
        "zone1": (frame["charge_sequence"] == True) & (frame["bars_charge_zone_to_second_loss"] <= 1),
        "fast6_pack2_In_In": (
            (frame["charge_sequence"] == True) & (frame["bars_to_second_loss"] <= 6) & (frame["Pack2"] == "In < In")
        ),
        "fast6_pack5_Down_In": (
            (frame["charge_sequence"] == True)
            & (frame["bars_to_second_loss"] <= 6)
            & (frame["Pack5"] == "In < In < React < Down < In")
        ),
        "pack5_Down_Stop": (
            (frame["charge_sequence"] == True) & (frame["Pack5"] == "In < In < React < Down < Stop")
        ),
    }

    summary_rows: list[dict[str, object]] = []
    trade_frames: list[pd.DataFrame] = []
    for name, mask in filters.items():
        subset = frame.loc[mask].copy()
        if subset.empty:
            continue
        summary, trades = evaluate_chain(name, subset, markets)
        summary_rows.append(summary)
        trade_frames.append(trades)

    output_dir = storage.output_dir
    summary_path = output_dir / "charge_three_leg_chain_summary.csv"
    trades_path = output_dir / "charge_three_leg_chain_trades.csv"
    summary_frame = pd.DataFrame(summary_rows)
    trades_frame = pd.concat(trade_frames, ignore_index=True) if trade_frames else pd.DataFrame()
    summary_frame.to_csv(summary_path, index=False)
    trades_frame.to_csv(trades_path, index=False)

    print(summary_path)
    print(summary_frame.to_string(index=False))
    print()
    print(trades_path)


if __name__ == "__main__":
    main()
