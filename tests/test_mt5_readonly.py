"""Live mode must be read-only: the code may use only MetaTrader5's market-data functions (lead rule).

Fails if any order, position, deal/order history, account or login function of the MetaTrader5 package appears
anywhere in the project code, or if the package is used other than as `import MetaTrader5 as mt5` with
allowlisted attributes. This file is excluded from the scan (it has to name the forbidden functions).
"""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCAN_DIRS = ["src", "app", "scripts"]

# Market data and connection only.
ALLOWED_MT5 = {"initialize", "shutdown", "last_error", "version", "symbols_get", "symbol_info", "symbol_select",
               "symbol_info_tick", "copy_rates_range", "copy_rates_from", "copy_rates_from_pos", "TIMEFRAME_M1"}
# Never allowed, in any form (trading, positions, history, account details, login, terminal/broker details).
FORBIDDEN = ["order_send", "order_check", "order_calc_margin", "order_calc_profit", "orders_get", "orders_total",
             "positions_get", "positions_total", "history_deals_get", "history_deals_total", "history_orders_get",
             "history_orders_total", "account_info", "terminal_info", "login", "Buy", "Sell", "TradeRequest",
             "TRADE_ACTION_DEAL", "TRADE_ACTION_PENDING", "ORDER_TYPE_BUY", "ORDER_TYPE_SELL"]


def code_files():
    me = Path(__file__).resolve()
    for d in SCAN_DIRS:
        for path in (ROOT / d).rglob("*.py") if (ROOT / d).exists() else []:
            if path.resolve() != me:
                yield path


def test_no_forbidden_metatrader5_functions_anywhere():
    hits = []
    for path in code_files():
        text = path.read_text(encoding="utf-8")
        for name in FORBIDDEN:
            if re.search(rf"\b{name}\b", text):
                hits.append(f"{path.relative_to(ROOT)}: {name}")
    assert not hits, f"forbidden MetaTrader5 names in code: {hits}"


def test_metatrader5_used_only_through_allowlist():
    problems = []
    for path in code_files():
        text = path.read_text(encoding="utf-8")
        if "MetaTrader5" not in text:
            continue
        if re.search(r"from\s+MetaTrader5\s+import", text) or re.search(r"getattr\(\s*mt5", text):
            problems.append(f"{path.relative_to(ROOT)}: import form or getattr")
        if re.search(r"^\s*import\s+MetaTrader5(?!\s+as\s+mt5\b)", text, flags=re.M):
            problems.append(f"{path.relative_to(ROOT)}: import MetaTrader5 must be 'as mt5'")
        for name in re.findall(r"\bmt5\.(\w+)", text):
            if name not in ALLOWED_MT5:
                problems.append(f"{path.relative_to(ROOT)}: mt5.{name}")
    assert not problems, problems


def test_the_scan_catches_a_forbidden_call(tmp_path):
    sample = "import MetaTrader5 as mt5\nmt5.order_send({})\n"
    assert any(re.search(rf"\b{n}\b", sample) for n in FORBIDDEN)
    assert [n for n in re.findall(r"\bmt5\.(\w+)", sample) if n not in ALLOWED_MT5] == ["order_send"]
