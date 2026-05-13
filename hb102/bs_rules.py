from __future__ import annotations

from collections.abc import Iterable

import pandas as pd


BS_RULE_MODE_TARGET_TABLE = "Target table"
BS_RULE_MODE_ULTIMATE_LEGACY_LOW_VOL = "Ultimate rules + Low Volatility < 70%"
BS_RULE_MODE_ULTIMATE_CRYPTO_LOW_VOL = "Ultimate Crypto + Low Volatility < 70%"
BS_RULE_MODE_ULTIMATE_FOREX_ALL_LOW_VOL = "Ultimate Forex/All Conservative + Low Volatility < 70%"
BS_RULE_MODE_ULTIMATE_ROBUST_BALANCED_LOW_VOL = "Ultimate Robust Balanced + Low Volatility < 70%"
BS_RULE_MODE_ULTIMATE_LOW_VOL = BS_RULE_MODE_ULTIMATE_CRYPTO_LOW_VOL
BS_RULE_MODE_OPTIONS = [
    BS_RULE_MODE_TARGET_TABLE,
    BS_RULE_MODE_ULTIMATE_CRYPTO_LOW_VOL,
    BS_RULE_MODE_ULTIMATE_FOREX_ALL_LOW_VOL,
    BS_RULE_MODE_ULTIMATE_ROBUST_BALANCED_LOW_VOL,
]

LOW_VOLATILITY_RANK_LIMIT = 0.70
VOLATILITY_RETURN_WINDOW = 48
VOLATILITY_RETURN_MIN_PERIODS = 24
VOLATILITY_RANK_WINDOW = 500
VOLATILITY_RANK_MIN_PERIODS = 100
CRYPTO_SYMBOL_TOKENS = frozenset(
    {
        "ADA",
        "AVAX",
        "BCH",
        "BNB",
        "BTC",
        "DASH",
        "DOGE",
        "DOT",
        "EOS",
        "ETH",
        "LINK",
        "LTC",
        "MATIC",
        "SHIB",
        "SKY",
        "SOL",
        "TON",
        "TRX",
        "USDT",
        "XLM",
        "XMR",
        "XRP",
        "ZEC",
    }
)

ULTIMATE_BUY_RULES = frozenset(
    {
        "Down < React < Down < In < In < In < React",
        "Down < React < Down < React < Down < In < React < Up < React",
        "Down < React < Up < React < Down < React < Down < Stop",
        "Down < React < Up < React < Up < In < React < Up < React",
        "Down < React < Up < React < Up < React < Up < React < Down < In",
        "Down < Stop < In < In < React < Up",
        "Down < Stop < React < Up < React < Up < In",
        "In < React < Down < In < React < Up < React < Down < React",
        "In < React < Down < React < Down < In < In",
        "In < React < Down < React < Down < In < Stop",
        "In < React < Down < Stop < React < Down < React < Up",
        "In < React < Up < React < Down < Stop < In",
        "In < React < Up < React < Up < React < Down < In < React",
        "React < Down < In < React < Down < In < React < Down < React",
        "React < Down < In < React < Down < React < Down < In < React",
        "React < Down < React < Down < In < React < Up < React < Down < React < Up",
        "React < Down < React < Down < In < React < Up < Stop",
        "React < Down < React < Down < React < Down < In < React < Up",
        "React < Down < React < Down < React < Down < In < React < Up < React",
        "React < Down < React < Down < React < Up < Stop < In",
        "React < Down < React < Down < React < Up < Stop < React < Up < React",
        "React < Down < React < Down < Stop < In < React < Down",
        "React < Down < React < Down < Stop < React < Down < React < Down",
        "React < Down < Stop < In < Stop < React",
        "React < Up < In < React < Up < React < Down < React < Up < React < Down",
        "React < Up < React < Up < React < Down < In < React < Up < React < Down",
        "Stop < In < React < Down < React < Up < React < Down",
        "Stop < React < Up < In < React < Down < React < Down",
        "Stop < React < Up < React < Up < React < Down < In",
        "Up < In < React < Up < React < Up < React < Down < React < Down",
        "Up < In < Stop < React < Down < React < Down < React",
        "Up < React < Up < React < Down < React < Down < Stop < React",
        "Up < React < Up < React < Down < React < Up < React < Up < React < Down",
    }
)

ULTIMATE_SELL_RULES = frozenset(
    {
        "Down < In < React < Down < In < Stop",
        "Down < In < React < Down < React < Up < React < Down < React",
        "Down < In < Stop < React < Up < React < Up",
        "In < In < React < Up < React < Up < In < React",
        "React < Down < In < In < React < Up < Stop",
        "React < Down < In < React < Down < React < Down < React < Down < React",
        "React < Up < React < Down < In < In < React < Up < React",
        "React < Up < React < Down < React < Up < In < React < Up < React < Up",
        "Stop < React < Down < React < Up < React < Down < React < Up",
        "Stop < React < Down < React < Up < React < Down < React < Up < React",
        "Stop < Stop < In < React < Up",
        "Up < React < Down < React < Down < React < Down < React < Up < React < Down",
        "Up < React < Down < React < Up < React < Down < Stop",
    }
)


FOREX_ALL_BUY_RULES = frozenset(
    {
        "Down < React < Down < In < In < In < React",
        "Down < React < Up < React < Up < React < Up < React < Down < In",
        "Down < Stop < In < In < React < Up",
        "Down < Stop < React < Up < React < Up < In",
        "In < React < Down < Stop < React < Down < React < Up",
        "In < React < Up < React < Down < Stop < In",
        "React < Down < In < React < Down < In < React < Down < React",
        "React < Down < React < Down < React < Up < Stop < React < Up < React",
        "React < Down < React < Down < Stop < React < Down < React < Down",
        "React < Up < In < React < Up < React < Down < React < Up < React < Down",
        "Stop < In < React < Down < React < Up < React < Down",
        "Up < In < Stop < React < Down < React < Down < React",
        "Up < React < Up < React < Down < React < Up < React < Up < React < Down",
    }
)

FOREX_ALL_SELL_RULES = frozenset(
    {
        "Down < In < Stop < React < Up < React < Up",
        "React < Up < React < Down < React < Up < In < React < Up < React < Up",
        "Stop < React < Down < React < Up < React < Down < React < Up < React",
    }
)

ROBUST_BALANCED_BUY_RULES = frozenset(
    {
        "Down < React < Down < In < In < In < React",
        "Down < React < Up < React < Up < In < React < Up < React",
        "In < React < Down < React < Down < In < Stop",
        "In < React < Up < React < Down < Stop < In",
        "React < Down < React < Down < In < React < Up < Stop",
        "React < Down < React < Down < React < Up < Stop < In",
        "Stop < React < Up < In < React < Down < React < Down",
        "Up < In < React < Up < React < Up < React < Down < React < Down",
    }
)

ROBUST_BALANCED_SELL_RULES = frozenset(
    {
        "Down < In < React < Down < In < Stop",
        "React < Down < In < In < React < Up < Stop",
        "React < Down < In < React < Down < React < Down < React < Down < React",
        "Stop < Stop < In < React < Up",
    }
)


def normalize_bs_rule_mode(value: str | None) -> str:
    text = str(value or "").strip()
    if not text:
        return BS_RULE_MODE_ULTIMATE_CRYPTO_LOW_VOL
    if text.casefold() == BS_RULE_MODE_ULTIMATE_LEGACY_LOW_VOL.casefold():
        return BS_RULE_MODE_ULTIMATE_CRYPTO_LOW_VOL
    for option in BS_RULE_MODE_OPTIONS:
        if text.casefold() == option.casefold():
            return option
    return BS_RULE_MODE_TARGET_TABLE


def default_bs_rule_mode_for_symbol(symbol: str | None) -> str:
    clean = "".join(char for char in str(symbol or "").upper() if char.isalnum())
    if any(token in clean for token in CRYPTO_SYMBOL_TOKENS):
        return BS_RULE_MODE_ULTIMATE_CRYPTO_LOW_VOL
    return BS_RULE_MODE_ULTIMATE_FOREX_ALL_LOW_VOL


def is_ultimate_bs_rule_mode(value: str | None) -> bool:
    return normalize_bs_rule_mode(value) in {
        BS_RULE_MODE_ULTIMATE_CRYPTO_LOW_VOL,
        BS_RULE_MODE_ULTIMATE_FOREX_ALL_LOW_VOL,
        BS_RULE_MODE_ULTIMATE_ROBUST_BALANCED_LOW_VOL,
    }


def is_forex_all_bs_rule_mode(value: str | None) -> bool:
    return normalize_bs_rule_mode(value) == BS_RULE_MODE_ULTIMATE_FOREX_ALL_LOW_VOL


def is_robust_balanced_bs_rule_mode(value: str | None) -> bool:
    return normalize_bs_rule_mode(value) == BS_RULE_MODE_ULTIMATE_ROBUST_BALANCED_LOW_VOL


def ultimate_rule_sets(value: str | None = None) -> tuple[frozenset[str], frozenset[str]]:
    if is_robust_balanced_bs_rule_mode(value):
        return ROBUST_BALANCED_BUY_RULES, ROBUST_BALANCED_SELL_RULES
    if is_forex_all_bs_rule_mode(value):
        return FOREX_ALL_BUY_RULES, FOREX_ALL_SELL_RULES
    return ULTIMATE_BUY_RULES, ULTIMATE_SELL_RULES


def all_ultimate_rules(value: str | None = None) -> frozenset[str]:
    buy_rules, sell_rules = ultimate_rule_sets(value)
    return buy_rules | sell_rules


def ultimate_required_history(value: str | None = None) -> int:
    return max((rule.count("<") + 1 for rule in all_ultimate_rules(value)), default=1)


def normalize_pack_pattern(value: object) -> str:
    return " < ".join(piece.strip() for piece in str(value or "").split("<") if piece.strip())


def calculate_volatility_rank(close: Iterable[object] | pd.Series) -> pd.Series:
    close_series = pd.to_numeric(pd.Series(close), errors="coerce")
    returns = close_series.pct_change()
    volatility = returns.rolling(VOLATILITY_RETURN_WINDOW, min_periods=VOLATILITY_RETURN_MIN_PERIODS).std()
    return volatility.rolling(VOLATILITY_RANK_WINDOW, min_periods=VOLATILITY_RANK_MIN_PERIODS).rank(pct=True)


def low_volatility_mask(close: Iterable[object] | pd.Series, limit: float = LOW_VOLATILITY_RANK_LIMIT) -> pd.Series:
    return calculate_volatility_rank(close).lt(float(limit)).fillna(False)


def latest_low_volatility(
    close: Iterable[object] | pd.Series,
    next_close: object | None = None,
    limit: float = LOW_VOLATILITY_RANK_LIMIT,
) -> bool:
    close_series = pd.Series(close)
    if next_close is not None:
        close_series = pd.concat([close_series, pd.Series([next_close])], ignore_index=True)
    if close_series.empty:
        return False
    mask = low_volatility_mask(close_series, limit=limit)
    return bool(mask.iloc[-1]) if len(mask) else False


def ultimate_side_from_packs(row_values: Iterable[object], low_volatility_ok: bool, rule_mode: str | None = None) -> str:
    if not low_volatility_ok:
        return ""
    buy_rules, sell_rules = ultimate_rule_sets(rule_mode)
    patterns = [normalize_pack_pattern(value) for value in row_values]
    if any(pattern in buy_rules for pattern in patterns):
        return "Buy"
    if any(pattern in sell_rules for pattern in patterns):
        return "Sell"
    return ""
