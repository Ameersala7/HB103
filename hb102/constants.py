from __future__ import annotations

DEFAULT_TARGET_HEADERS = ["On/Off", "Over Buy", "Over Sell", "Skip"]

DEFAULT_TARGET_ROWS = [
    {
        "On/Off": "In < In < React",
        "Over Buy": "No < Roal",
        "Over Sell": "No < Roal",
        "Skip": "In < Stop < React < Up < React < Up",
    },
    {
        "On/Off": "In < Stop < React",
        "Over Buy": "",
        "Over Sell": "",
        "Skip": "In < In < React < Up < Stop",
    },
    {
        "On/Off": "",
        "Over Buy": "",
        "Over Sell": "",
        "Skip": "In < In < React < Up < In",
    },
    {
        "On/Off": "",
        "Over Buy": "",
        "Over Sell": "",
        "Skip": "In < Stop < React < Down < React < Down",
    },
    {
        "On/Off": "",
        "Over Buy": "",
        "Over Sell": "",
        "Skip": "In < In < React < Down < Stop",
    },
    {
        "On/Off": "",
        "Over Buy": "",
        "Over Sell": "",
        "Skip": "In < In < React < Down < In",
    },
]

DEFAULT_HISTORY_LENGTH = 19
DEFAULT_TIMEFRAME = "M15"
DEFAULT_BUY_WIN = 0.0025
DEFAULT_BUY_LOSE = -0.0035
DEFAULT_WORKER_POLL_SECONDS = 1
DEFAULT_DASHBOARD_REFRESH_MODE = "times"
DEFAULT_DASHBOARD_REFRESH_SECONDS = 60
DEFAULT_DASHBOARD_REFRESH_TIMES = "xx:00, xx:15, xx:30, xx:45"
INTERNAL_ORDER_DEVIATION = 1
INTERNAL_ORDER_MAGIC = 260422

BASE_GET_COLUMNS = [
    "1st",
    "6th",
    "open_time",
    "open",
    "high",
    "low",
    "close",
    "6th_Close",
    "Change",
    "Pattern",
    "B/S",
    "W/L",
    "Status",
    "Win Time",
    "Lost Time",
    "Hook",
    "Drop",
    "Risk",
]
