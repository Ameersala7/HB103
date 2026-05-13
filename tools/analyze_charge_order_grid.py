from __future__ import annotations

from pathlib import Path
import sys

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hb102.constants import DEFAULT_BUY_LOSE, DEFAULT_BUY_WIN
from hb102.storage import AppStorage


STOP_FRACTION = abs(float(DEFAULT_BUY_LOSE))
CHARGE_TARGET = STOP_FRACTION
RECOVERY_TARGET = float(DEFAULT_BUY_WIN)
MAX_CHARGE_ORDERS = 12
MAX_RECOVERY_ORDERS = 12


def build_grid(summary: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for _, result in summary.iterrows():
        trades = int(result["trades"])
        charge_wins = int(result["charge_wins"])
        charge_losses = int(result["charge_losses"])
        recovery_wins = int(result["recovery_wins"])
        recovery_losses = int(result["recovery_losses"])

        for charge_orders in range(1, MAX_CHARGE_ORDERS + 1):
            for recovery_orders in range(0, MAX_RECOVERY_ORDERS + 1):
                charge_win_net = -STOP_FRACTION + charge_orders * CHARGE_TARGET

                if recovery_orders == 0:
                    recovery_win_net = -STOP_FRACTION - charge_orders * STOP_FRACTION
                    full_fail_net = recovery_win_net
                    total_pl = charge_wins * charge_win_net + charge_losses * full_fail_net
                    full_fail_rate = charge_losses / trades if trades else 0.0
                    net_positive = charge_wins if charge_win_net > 0 else 0
                    breakeven_or_better = charge_wins if charge_win_net >= 0 else 0
                else:
                    recovery_win_net = -STOP_FRACTION - charge_orders * STOP_FRACTION + recovery_orders * RECOVERY_TARGET
                    full_fail_net = -STOP_FRACTION - charge_orders * STOP_FRACTION - recovery_orders * STOP_FRACTION
                    total_pl = (
                        charge_wins * charge_win_net
                        + recovery_wins * recovery_win_net
                        + recovery_losses * full_fail_net
                    )
                    full_fail_rate = recovery_losses / trades if trades else 0.0
                    net_positive = (charge_wins if charge_win_net > 0 else 0) + (
                        recovery_wins if recovery_win_net > 0 else 0
                    )
                    breakeven_or_better = (charge_wins if charge_win_net >= 0 else 0) + (
                        recovery_wins if recovery_win_net >= 0 else 0
                    )

                rows.append(
                    {
                        "filter": result["filter"],
                        "trades": trades,
                        "charge_orders": charge_orders,
                        "recovery_orders": recovery_orders,
                        "charge_win_net": charge_win_net,
                        "recovery_win_net": recovery_win_net,
                        "full_fail_net": full_fail_net,
                        "avg_pl": total_pl / trades if trades else 0.0,
                        "avg_pl_pct": (total_pl / trades * 100.0) if trades else 0.0,
                        "total_pl_pct_units": total_pl * 100.0,
                        "net_positive_rate": net_positive / trades if trades else 0.0,
                        "breakeven_or_better_rate": breakeven_or_better / trades if trades else 0.0,
                        "full_fail_rate": full_fail_rate,
                    }
                )
    return pd.DataFrame(rows)


def main() -> None:
    storage = AppStorage(ROOT)
    settings = storage.load_settings()
    storage.set_active_settings(settings)

    summary_path = storage.output_dir / "charge_three_leg_chain_summary.csv"
    if not summary_path.exists():
        raise FileNotFoundError(f"Run tools/analyze_charge_three_leg_chain.py first: {summary_path}")

    summary = pd.read_csv(summary_path)
    grid = build_grid(summary)
    output_path = storage.output_dir / "charge_order_count_grid.csv"
    grid.to_csv(output_path, index=False)

    positive = grid.loc[grid["avg_pl"] > 0].copy()
    positive["worst_loss_abs"] = positive["full_fail_net"].abs()
    minimum_positive = positive.sort_values(["filter", "worst_loss_abs", "charge_orders", "recovery_orders"])
    minimum_positive = minimum_positive.groupby("filter", as_index=False).head(5)

    print(output_path)
    print()
    print("Minimum positive-EV order counts by filter")
    if minimum_positive.empty:
        print("No positive-EV combinations found.")
    else:
        print(
            minimum_positive[
                [
                    "filter",
                    "charge_orders",
                    "recovery_orders",
                    "avg_pl_pct",
                    "net_positive_rate",
                    "breakeven_or_better_rate",
                    "full_fail_rate",
                    "charge_win_net",
                    "recovery_win_net",
                    "full_fail_net",
                ]
            ].to_string(index=False)
        )


if __name__ == "__main__":
    main()
