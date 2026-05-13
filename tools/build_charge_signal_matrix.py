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
from tools.analyze_charge_recovery import load_markets, scan_recovery
from tools.analyze_charge_strategy import add_after_trigger_charge_pct


STOP_FRACTION = abs(float(DEFAULT_BUY_LOSE))
RECOVERY_TARGET = float(DEFAULT_BUY_WIN)

TARGETS = {
    "0.25%": 0.0025,
    "0.35%": 0.0035,
    "0.40%": 0.0040,
    "0.50%": 0.0050,
    "0.75%": 0.0075,
    "1.00%": 0.0100,
}


def load_charge_analysis(storage: AppStorage) -> pd.DataFrame:
    path = storage.output_dir / "charge_analysis_all_built.csv"
    if not path.exists():
        raise FileNotFoundError(f"Run tools/analyze_charge.py first: {path}")

    frame = pd.read_csv(path)
    numeric_columns = [
        "row_number",
        "entry_price",
        "lose_price",
        "charge_zone_price",
        "Charge %",
        "Charge Zone Breakeven Gap %",
        "bars_to_first_loss",
        "bars_to_charge_zone",
        "bars_to_second_loss",
        "bars_charge_zone_to_second_loss",
    ]
    for column in numeric_columns:
        if column in frame.columns:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame["signal_time_dt"] = pd.to_datetime(frame["signal_time"], errors="coerce")
    return frame


def add_recovery_column(frame: pd.DataFrame, storage: AppStorage) -> pd.DataFrame:
    output = frame.copy()
    output["Recovery"] = False
    output["Recovery Outcome"] = ""

    markets = load_markets(output, storage)
    default_charge_failed = (output["charge_sequence"] == True) & (
        output["Charge % After Trigger Bar"].fillna(0.0) < STOP_FRACTION
    )
    for index, row in output.loc[default_charge_failed].iterrows():
        outcome = scan_recovery(row, markets, RECOVERY_TARGET, STOP_FRACTION)
        output.loc[index, "Recovery Outcome"] = outcome
        output.loc[index, "Recovery"] = outcome == "win"

    return output


def add_filter_target_columns(frame: pd.DataFrame) -> pd.DataFrame:
    output = frame.copy()
    charge_sequence = output["charge_sequence"] == True
    after_trigger = output["Charge % After Trigger Bar"].fillna(0.0)

    filters = {
        "fast6": charge_sequence & (output["bars_to_second_loss"] <= 6),
        "fast6_pack2_In_In": charge_sequence
        & (output["bars_to_second_loss"] <= 6)
        & (output["Pack2"] == "In < In"),
        "fast6_pack5_Down_In": charge_sequence
        & (output["bars_to_second_loss"] <= 6)
        & (output["Pack5"] == "In < In < React < Down < In"),
        "pack5_Down_Stop": charge_sequence & (output["Pack5"] == "In < In < React < Down < Stop"),
    }

    for filter_name, mask in filters.items():
        for label, target in TARGETS.items():
            output[f"{filter_name} {label}"] = mask & (after_trigger >= target)

    return output


def build_summary(frame: pd.DataFrame, boolean_columns: list[str]) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    total_rows = len(frame)
    for column in boolean_columns:
        true_count = int(frame[column].sum())
        rows.append(
            {
                "column": column,
                "true_count": true_count,
                "false_count": int(total_rows - true_count),
                "true_rate": true_count / total_rows if total_rows else 0.0,
            }
        )
    return pd.DataFrame(rows)


def write_csv_with_fallback(frame: pd.DataFrame, path: Path) -> Path:
    try:
        frame.to_csv(path, index=False)
        return path
    except PermissionError:
        fallback = path.with_name(f"{path.stem}_new{path.suffix}")
        frame.to_csv(fallback, index=False)
        return fallback


def main() -> None:
    storage = AppStorage(ROOT)
    settings = storage.load_settings()
    storage.set_active_settings(settings)

    frame = load_charge_analysis(storage)
    frame = add_after_trigger_charge_pct(frame, storage)
    frame = attach_packs(frame, storage)
    frame["Strategy A"] = frame["status"].fillna("").astype(str).str.strip().str.upper().eq("WIN")
    frame = add_recovery_column(frame, storage)
    frame = add_filter_target_columns(frame)

    boolean_columns = [
        "Strategy A",
        "Recovery",
        *[f"{filter_name} {label}" for filter_name in ["fast6", "fast6_pack2_In_In", "fast6_pack5_Down_In", "pack5_Down_Stop"] for label in TARGETS],
    ]

    output_dir = storage.output_dir
    full_path = output_dir / "charge_signal_matrix_all_built.csv"
    summary_path = output_dir / "charge_signal_matrix_summary.csv"
    written_full_path = write_csv_with_fallback(frame, full_path)
    written_summary_path = write_csv_with_fallback(build_summary(frame, boolean_columns), summary_path)

    print(written_full_path)
    print(written_summary_path)
    print(f"Rows: {len(frame)}")
    print(pd.read_csv(written_summary_path).to_string(index=False))


if __name__ == "__main__":
    main()
