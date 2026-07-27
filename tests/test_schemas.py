import math
from typing import Any

import pytest
from pydantic import ValidationError

from fraud_platform.schemas import TransactionInput


@pytest.fixture
def valid_transaction() -> dict[str, Any]:
    return {
        "amount": 250.0,
        "transaction_hour": 12,
        "foreign_transaction": 0,
        "location_mismatch": 0,
        "device_trust_score": 0.7,
        "velocity_last_24h": 3,
        "cardholder_age": 35,
        "merchant_category": "retail",
    }


def test_valid_transaction_is_accepted(
    valid_transaction: dict[str, Any],
) -> None:
    transaction = TransactionInput.model_validate(valid_transaction)

    assert transaction.amount == 250.0
    assert transaction.transaction_hour == 12
    assert transaction.foreign_transaction == 0
    assert transaction.location_mismatch == 0
    assert transaction.device_trust_score == 0.7
    assert transaction.velocity_last_24h == 3
    assert transaction.cardholder_age == 35
    assert transaction.merchant_category == "retail"


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("amount", -0.01),
        ("amount", 1_000_000.01),
        ("transaction_hour", -1),
        ("transaction_hour", 24),
        ("device_trust_score", -0.01),
        ("device_trust_score", 1.01),
        ("velocity_last_24h", -1),
        ("velocity_last_24h", 10_001),
        ("cardholder_age", 17),
        ("cardholder_age", 121),
        ("foreign_transaction", 2),
        ("foreign_transaction", -1),
        ("location_mismatch", 2),
        ("location_mismatch", -1),
    ],
)
def test_invalid_numeric_values_are_rejected(
    valid_transaction: dict[str, Any],
    field: str,
    value: object,
) -> None:
    valid_transaction[field] = value

    with pytest.raises(ValidationError):
        TransactionInput.model_validate(valid_transaction)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("amount", math.nan),
        ("amount", math.inf),
        ("amount", -math.inf),
        ("device_trust_score", math.nan),
        ("device_trust_score", math.inf),
        ("device_trust_score", -math.inf),
    ],
)
def test_non_finite_values_are_rejected(
    valid_transaction: dict[str, Any],
    field: str,
    value: float,
) -> None:
    valid_transaction[field] = value

    with pytest.raises(ValidationError):
        TransactionInput.model_validate(valid_transaction)


@pytest.mark.parametrize(
    "merchant_category",
    [
        "retail",
        "travel",
        "online",
        "grocery",
        "entertainment",
    ],
)
def test_supported_merchant_categories_are_accepted(
    valid_transaction: dict[str, Any],
    merchant_category: str,
) -> None:
    valid_transaction["merchant_category"] = merchant_category

    transaction = TransactionInput.model_validate(valid_transaction)

    assert transaction.merchant_category == merchant_category


def test_unknown_merchant_category_is_rejected(
    valid_transaction: dict[str, Any],
) -> None:
    valid_transaction["merchant_category"] = "cryptocurrency"

    with pytest.raises(ValidationError):
        TransactionInput.model_validate(valid_transaction)


def test_non_string_merchant_category_is_rejected(
    valid_transaction: dict[str, Any],
) -> None:
    valid_transaction["merchant_category"] = 123

    with pytest.raises(ValidationError):
        TransactionInput.model_validate(valid_transaction)


def test_missing_field_is_rejected(
    valid_transaction: dict[str, Any],
) -> None:
    valid_transaction.pop("amount")

    with pytest.raises(ValidationError):
        TransactionInput.model_validate(valid_transaction)


def test_unexpected_field_is_rejected(
    valid_transaction: dict[str, Any],
) -> None:
    valid_transaction["customer_name"] = "Example Customer"

    with pytest.raises(ValidationError):
        TransactionInput.model_validate(valid_transaction)


def test_whitespace_is_removed_from_category(
    valid_transaction: dict[str, Any],
) -> None:
    valid_transaction["merchant_category"] = " retail "

    transaction = TransactionInput.model_validate(valid_transaction)

    assert transaction.merchant_category == "retail"


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("amount", 0.0),
        ("amount", 1_000_000.0),
        ("transaction_hour", 0),
        ("transaction_hour", 23),
        ("device_trust_score", 0.0),
        ("device_trust_score", 1.0),
        ("velocity_last_24h", 0),
        ("velocity_last_24h", 10_000),
        ("cardholder_age", 18),
        ("cardholder_age", 120),
    ],
)
def test_numeric_boundary_values_are_accepted(
    valid_transaction: dict[str, Any],
    field: str,
    value: object,
) -> None:
    valid_transaction[field] = value

    transaction = TransactionInput.model_validate(valid_transaction)

    assert getattr(transaction, field) == value


def test_reject_non_finite_numbers_returns_valid_value() -> None:
    result = TransactionInput.reject_non_finite_numbers(250.5)

    assert result == 250.5


def test_reject_non_finite_numbers_rejects_nan_directly() -> None:
    with pytest.raises(
        ValueError,
        match="cannot be NaN",
    ):
        TransactionInput.reject_non_finite_numbers(math.nan)


@pytest.mark.parametrize(
    "value",
    [
        math.inf,
        -math.inf,
    ],
)
def test_reject_non_finite_numbers_rejects_infinity_directly(
    value: float,
) -> None:
    with pytest.raises(
        ValueError,
        match="must be finite",
    ):
        TransactionInput.reject_non_finite_numbers(value)
