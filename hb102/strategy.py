from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime
from typing import Any

import pandas as pd


@dataclass(frozen=True)
class StrategyLevels:
    side: str
    tp_percent: float
    lose_percent: float
    tp_price: float
    lose_trigger_price: float
    recovery_target_price: float


@dataclass(frozen=True)
class StrategyPositionState:
    symbol: str
    side: str
    anchor_price: float
    entry_time: datetime | None
    current_price: float | None
    tp_price: float
    lose_trigger_price: float
    recovery_target_price: float
    mode: str
    should_close: bool
    close_reason: str | None
    observed_extreme_price: float | None
    adverse_excursion_pct: float | None
    recovery_trigger_time: datetime | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def build_strategy_levels(side: str, anchor_price: float, buy_win: float, buy_lose: float) -> StrategyLevels:
    side_upper = side.strip().upper()
    if side_upper == "BUY":
        tp_percent = float(buy_win)
        lose_percent = float(buy_lose)
    elif side_upper == "SELL":
        tp_percent = float(-buy_win)
        lose_percent = float(-buy_lose)
    else:
        raise ValueError(f"Unsupported side: {side}")

    return StrategyLevels(
        side=side_upper,
        tp_percent=tp_percent,
        lose_percent=lose_percent,
        tp_price=float(anchor_price) * (1.0 + tp_percent),
        lose_trigger_price=float(anchor_price) * (1.0 + lose_percent),
        recovery_target_price=float(anchor_price),
    )


def evaluate_strategy_position(
    symbol: str,
    side: str,
    anchor_price: float,
    entry_time: datetime | None,
    tick: dict[str, Any] | None,
    rates_since_entry: pd.DataFrame,
    buy_win: float,
    buy_lose: float,
    prior_recovery_triggered: bool = False,
    prior_recovery_trigger_time: datetime | None = None,
    recovery_target_price: float | None = None,
) -> StrategyPositionState:
    levels = build_strategy_levels(side, anchor_price, buy_win, buy_lose)
    recovery_target = float(recovery_target_price) if recovery_target_price not in (None, "") else levels.recovery_target_price
    side_upper = levels.side
    market_df = rates_since_entry.copy()
    if "open_time" in market_df.columns:
        market_df["open_time"] = pd.to_datetime(market_df["open_time"], errors="coerce")

    current_price = None
    loss_price = None
    tick_time = None
    if tick:
        # A position closes on the opposite quote: BUY closes at Bid, SELL closes at Ask.
        raw_current_price = tick.get("bid") if side_upper == "BUY" else tick.get("ask")
        if raw_current_price not in (None, ""):
            current_price = float(raw_current_price)
            loss_price = current_price
        tick_time = tick.get("tick_time")

    recovery_triggered = bool(prior_recovery_triggered)
    recovery_trigger_time = prior_recovery_trigger_time
    observed_extreme_price = None
    adverse_excursion_pct = None

    if side_upper == "BUY":
        low_candidates: list[float] = []
        if "low" in market_df.columns and not market_df.empty:
            low_candidates.extend(pd.to_numeric(market_df["low"], errors="coerce").dropna().tolist())
        if loss_price is not None:
            low_candidates.append(loss_price)

        if low_candidates:
            observed_extreme_price = float(min(low_candidates))
            adverse_excursion_pct = (observed_extreme_price - float(anchor_price)) / float(anchor_price)

        if not market_df.empty and "low" in market_df.columns:
            recovery_rows = market_df.loc[pd.to_numeric(market_df["low"], errors="coerce") <= levels.lose_trigger_price]
            if not recovery_rows.empty:
                recovery_triggered = True
                recovery_trigger_time = recovery_rows["open_time"].iloc[0]
        if loss_price is not None and loss_price <= levels.lose_trigger_price:
            recovery_triggered = True
            recovery_trigger_time = recovery_trigger_time or tick_time

        mode = "recovery" if recovery_triggered else "normal"
        should_close = current_price is not None and (
            current_price >= recovery_target if recovery_triggered else current_price >= levels.tp_price
        )
        close_reason = "breakeven_return" if recovery_triggered and should_close else ("take_profit" if should_close else None)
    else:
        high_candidates: list[float] = []
        if "high" in market_df.columns and not market_df.empty:
            high_candidates.extend(pd.to_numeric(market_df["high"], errors="coerce").dropna().tolist())
        if loss_price is not None:
            high_candidates.append(loss_price)

        if high_candidates:
            observed_extreme_price = float(max(high_candidates))
            adverse_excursion_pct = (float(anchor_price) - observed_extreme_price) / float(anchor_price)

        if not market_df.empty and "high" in market_df.columns:
            recovery_rows = market_df.loc[pd.to_numeric(market_df["high"], errors="coerce") >= levels.lose_trigger_price]
            if not recovery_rows.empty:
                recovery_triggered = True
                recovery_trigger_time = recovery_rows["open_time"].iloc[0]
        if loss_price is not None and loss_price >= levels.lose_trigger_price:
            recovery_triggered = True
            recovery_trigger_time = recovery_trigger_time or tick_time

        mode = "recovery" if recovery_triggered else "normal"
        should_close = current_price is not None and (
            current_price <= recovery_target if recovery_triggered else current_price <= levels.tp_price
        )
        close_reason = "breakeven_return" if recovery_triggered and should_close else ("take_profit" if should_close else None)

    return StrategyPositionState(
        symbol=symbol,
        side=side_upper,
        anchor_price=float(anchor_price),
        entry_time=entry_time,
        current_price=current_price,
        tp_price=levels.tp_price,
        lose_trigger_price=levels.lose_trigger_price,
        recovery_target_price=recovery_target,
        mode=mode,
        should_close=bool(should_close),
        close_reason=close_reason,
        observed_extreme_price=observed_extreme_price,
        adverse_excursion_pct=adverse_excursion_pct,
        recovery_trigger_time=recovery_trigger_time,
    )
