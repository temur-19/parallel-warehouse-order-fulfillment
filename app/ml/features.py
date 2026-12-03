from __future__ import annotations

import numpy as np
import pandas as pd


RAW_FEATURE_COLUMNS = (
    "step",
    "amount",
    "oldbalanceOrg",
    "oldbalanceDest",
    "isFlaggedFraud",
    "type",
)

ENGINEERED_FEATURE_COLUMNS = (
    "amount_log",
    "amount_to_balance",
    "balance_after_transfer",
    "drains_account",
    "dest_is_empty",
    "hour_of_day",
)


def add_engineered_features(data: pd.DataFrame) -> pd.DataFrame:
    missing_columns = set(RAW_FEATURE_COLUMNS).difference(data.columns)
    if missing_columns:
        raise ValueError(
            "Missing raw model features: "
            + ", ".join(sorted(missing_columns))
        )

    amount = data["amount"].to_numpy(dtype=np.float32, copy=False)
    origin_balance = data["oldbalanceOrg"].to_numpy(
        dtype=np.float32, copy=False
    )
    destination_balance = data["oldbalanceDest"].to_numpy(
        dtype=np.float32, copy=False
    )
    step = data["step"].to_numpy(dtype=np.int32, copy=False)

    balance_after_transfer = np.maximum(
        origin_balance - amount, np.float32(0)
    )
    amount_to_balance = np.divide(
        amount,
        origin_balance,
        out=np.zeros_like(amount),
        where=origin_balance != 0,
    )

    result = data.copy(deep=False)
    result["amount_log"] = np.log1p(np.maximum(amount, np.float32(0)))
    result["amount_to_balance"] = amount_to_balance
    result["balance_after_transfer"] = balance_after_transfer
    result["drains_account"] = (
        (amount > 0) & (amount >= origin_balance)
    ).astype(np.int8)
    result["dest_is_empty"] = (destination_balance <= 0).astype(np.int8)
    result["hour_of_day"] = ((step - 1) % 24).astype(np.int8)
    return result
