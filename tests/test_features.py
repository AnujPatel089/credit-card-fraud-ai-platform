from typing import Any

import pandas as pd
import pytest
from pydantic import ValidationError

from fraud_platform.features import (
    build_input_frame,
    engineer_transaction_features,
)
from fraud_platform.schemas import TransactionInput


@pytest.fixture
def valid_transaction() -> dict[str, Any]:
    return {
        "amount": 200.0,
        "transaction_hour": 12,
        "foreign_transaction": 0,
        "location_mismatch": 0,
        "device_trust_score": 0.5,
        "velocity_last_24h": 5,
        "cardholder_age": 35,
        "merchant_category": "retail",
    }


def test_feature_boundaries_are_not_triggered(
    valid_transaction: dict[str, Any],
) -> None:
    result = engineer_transaction_features(valid_transaction)

    assert result["high_amount_flag"] == 0
    assert result["high_velocity_flag"] == 0
    assert result["low_trust_device"] == 0
    assert result["night_transaction"] == 0
    assert result["risk_score"] == 0


def test_suspicious_features_are_created(
    valid_transaction: dict[str, Any],
) -> None:
    valid_transaction.update(
        {
            "amount": 201.0,
            "transaction_hour": 2,
            "foreign_transaction": 1,
            "location_mismatch": 1,
            "device_trust_score": 0.29,
            "velocity_last_24h": 6,
        }
    )

    result = engineer_transaction_features(valid_transaction)

    assert result["high_amount_flag"] == 1
    assert result["night_transaction"] == 1
    assert result["high_velocity_flag"] == 1
    assert result["low_trust_device"] == 1
    assert result["risk_score"] == 9


def test_validated_transaction_input_is_accepted(
    valid_transaction: dict[str, Any],
) -> None:
    transaction = TransactionInput.model_validate(valid_transaction)

    result = engineer_transaction_features(transaction)

    assert result["amount"] == 200.0
    assert result["merchant_category"] == "retail"
    assert result["risk_score"] == 0


def test_missing_required_field_raises_validation_error(
    valid_transaction: dict[str, Any],
) -> None:
    valid_transaction.pop("amount")

    with pytest.raises(ValidationError):
        engineer_transaction_features(valid_transaction)


def test_engineered_output_contains_raw_fields(
    valid_transaction: dict[str, Any],
) -> None:
    result = engineer_transaction_features(valid_transaction)

    assert result["amount"] == 200.0
    assert result["merchant_category"] == "retail"
    assert result["cardholder_age"] == 35


def test_build_input_frame_returns_single_row_dataframe(
    valid_transaction: dict[str, Any],
) -> None:
    frame = build_input_frame(valid_transaction)

    assert isinstance(frame, pd.DataFrame)
    assert frame.shape[0] == 1
    assert frame.loc[0, "amount"] == 200.0
    assert frame.loc[0, "merchant_category"] == "retail"
    assert frame.loc[0, "risk_score"] == 0
