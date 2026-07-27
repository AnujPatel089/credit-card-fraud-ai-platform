"""Validated input schemas for fraud-model inference."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

MerchantCategory = Literal[
    "retail",
    "travel",
    "online",
    "grocery",
    "entertainment",
]


class TransactionInput(BaseModel):
    """Validated raw transaction input for model inference."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
    )

    amount: float = Field(
        ge=0.0,
        le=1_000_000.0,
        description="Transaction amount in the application currency.",
    )

    transaction_hour: int = Field(
        ge=0,
        le=23,
        description="Hour of the transaction using a 24-hour clock.",
    )

    foreign_transaction: Literal[0, 1]

    location_mismatch: Literal[0, 1]

    device_trust_score: float = Field(
        ge=0.0,
        le=1.0,
        description="Device trust score between zero and one.",
    )

    velocity_last_24h: int = Field(
        ge=0,
        le=10_000,
        description="Number of transactions during the previous 24 hours.",
    )

    cardholder_age: int = Field(
        ge=18,
        le=120,
    )

    merchant_category: MerchantCategory

    @field_validator("merchant_category", mode="before")
    @classmethod
    def normalise_merchant_category(
        cls,
        value: object,
    ) -> object:
        """Strip surrounding whitespace before category validation."""

        if isinstance(value, str):
            return value.strip()

        return value

    @field_validator("amount", "device_trust_score")
    @classmethod
    def reject_non_finite_numbers(
        cls,
        value: float,
    ) -> float:
        """Reject NaN and infinite numeric values."""

        if value != value:
            raise ValueError("Value cannot be NaN.")

        if value in {
            float("inf"),
            float("-inf"),
        }:
            raise ValueError("Value must be finite.")

        return value
