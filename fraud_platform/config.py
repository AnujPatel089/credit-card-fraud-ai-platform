"""Versioned configuration for fraud feature and risk rules."""

from dataclasses import dataclass


@dataclass(frozen=True)
class FeatureThresholds:
    """Thresholds used to create domain-derived features.

    These are currently prototype domain assumptions and are not verified
    financial-industry rules.
    """

    high_amount: float = 200.0
    night_start_hour: int = 0
    night_end_hour: int = 5
    high_velocity: int = 5
    low_device_trust: float = 0.30


@dataclass(frozen=True)
class RiskThresholds:
    """Boundaries used to map model scores to readable risk levels."""

    medium: float = 0.30
    high: float = 0.60
    critical: float = 0.85


FEATURE_THRESHOLDS = FeatureThresholds()
RISK_THRESHOLDS = RiskThresholds()
