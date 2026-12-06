"""Position sizing from a volatility forecast (brief section 8; lead decision 3 for the fixed-lot arms).

    F       = forecast hourly move in dollars = sqrt(h_var) * P_h
    stop    = k * F                                  (k = 2)
    size_oz = (balance * risk share) / stop
    lots    = size_oz / contract size                (100 oz per lot)

A real broker only accepts whole lot steps (0.01 lot = 1 oz) and a minimum lot. `round_lots` rounds *down*
(never more risk than asked) and says when even the minimum lot would risk more than the target, which is the
"skip, or accept X% risk" case of the worked example in brief section 10.
"""

import numpy as np


def forecast_move_usd(h_var, price):
    """Forecast hourly move in dollars from a variance forecast of the hourly log return."""
    return np.sqrt(np.asarray(h_var, dtype=float)) * np.asarray(price, dtype=float)


def size_oz(balance, risk_share, move_usd, k):
    """Ounces so that a stop k x the forecast move loses `risk_share` of the balance."""
    return balance * risk_share / (k * np.asarray(move_usd, dtype=float))


def round_lots(size_oz_exact, contract_oz=100, lot_step=0.01, min_lot=0.01):
    """Round an exact size down to the lot step. Returns (lots, below_minimum).

    below_minimum is True where the exact size is under the minimum lot: the trade should be skipped, because
    even the minimum lot risks more than the target. Lots are then 0.
    """
    exact_lots = np.asarray(size_oz_exact, dtype=float) / contract_oz
    lots = np.floor(exact_lots / lot_step + 1e-9) * lot_step
    below = exact_lots < min_lot - 1e-12
    lots = np.where(below, 0.0, lots)
    return lots, below


def risk_at_min_lot(balance, move_usd, k, contract_oz=100, min_lot=0.01):
    """Share of the balance lost at the stop if the minimum lot is traded anyway."""
    return min_lot * contract_oz * k * np.asarray(move_usd, dtype=float) / balance


def rms_dollar_move(rv, price):
    """RMS$ = sqrt(mean((RV_h x P_h)^2)), the root-mean-square hourly dollar move (lead decision 3)."""
    d = np.asarray(rv, dtype=float) * np.asarray(price, dtype=float)
    return float(np.sqrt(np.mean(d ** 2)))


def lot_decision(balance, risk_share, move_usd, k=2.0, contract_oz=100, lot_step=0.01, min_lot=0.01):
    """Everything the app shows for one forecast (brief section 9 and its worked example).

    Returns a dict: stop distance, exact lots, lots rounded down, whether to skip, the risk actually taken after
    rounding, the risk of the minimum lot, and the message for the user."""
    stop = k * float(move_usd)
    exact_oz = float(size_oz(balance, risk_share, move_usd, k))
    lots, below = round_lots(exact_oz, contract_oz, lot_step, min_lot)
    lots, below = float(lots), bool(below)
    min_risk_pct = float(risk_at_min_lot(balance, move_usd, k, contract_oz, min_lot)) * 100
    if below:
        message = (f"Even {min_lot:.2f} lots risks {min_risk_pct:.1f}%: skip, or accept the higher risk")
    else:
        message = f"Trade {lots:.2f} lots"
    return {"stop_usd": stop, "exact_lots": exact_oz / contract_oz, "lots": lots, "skip": below,
            "risk_pct_after_rounding": lots * contract_oz * stop / balance * 100, "risk_pct_at_min_lot": min_risk_pct,
            "message": message}
