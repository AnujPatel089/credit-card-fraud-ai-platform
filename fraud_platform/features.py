"""Feature engineering for fraud-model inputs."""

from collections.abc import Mapping
from typing import Any

import pandas as pd

from fraud_platform.config import FEATURE_THRESHOLDS, FeatureThresholds
from fraud_platform.schemas import TransactionInput


def engineer_transaction_features(
    transaction: TransactionInput | Mapping[str, Any],
    thresholds: FeatureThresholds = FEATURE_THRESHOLDS,
) -> dict[str, Any]:
    """Create model features from one validated raw transaction.

    Parameters
    ----------
    transaction:
        A validated TransactionInput object or raw input mapping.
    thresholds:
        Versioned thresholds controlling derived features.

    Returns
    -------
    dict[str, Any]
        Raw and engineered model features.

    Raises
    ------
    pydantic.ValidationError
        If the transaction contains invalid or missing data.
    """
    if isinstance(transaction, TransactionInput):
        validated = transaction
    else:
        validated = TransactionInput.model_validate(transaction)

    transaction_data = validated.model_dump()

    high_amount_flag = int(validated.amount > thresholds.high_amount)

    night_transaction = int(
        thresholds.night_start_hour
        <= validated.transaction_hour
        <= thresholds.night_end_hour
    )

    high_velocity_flag = int(validated.velocity_last_24h > thresholds.high_velocity)

    low_trust_device = int(validated.device_trust_score < thresholds.low_device_trust)

    risk_score = (
        validated.foreign_transaction * 2
        + validated.location_mismatch * 2
        + high_velocity_flag * 2
        + night_transaction
        + low_trust_device * 2
    )

    return {
        **transaction_data,
        "high_amount_flag": high_amount_flag,
        "night_transaction": night_transaction,
        "high_velocity_flag": high_velocity_flag,
        "low_trust_device": low_trust_device,
        "risk_score": risk_score,
    }


def build_input_frame(
    transaction: TransactionInput | Mapping[str, Any],
) -> pd.DataFrame:
    """Build a single-row validated model input DataFrame."""

    engineered = engineer_transaction_features(transaction)

    return pd.DataFrame([engineered])
