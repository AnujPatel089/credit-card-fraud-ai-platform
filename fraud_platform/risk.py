"""Risk classification and decision-support rules."""

from fraud_platform.config import RISK_THRESHOLDS, RiskThresholds


def validate_score(score: float) -> float:
    """Validate that a model score is between zero and one."""

    score = float(score)

    if not 0.0 <= score <= 1.0:
        raise ValueError(f"Model score must be between 0 and 1; received {score}.")

    return score


def get_risk_level(
    score: float,
    thresholds: RiskThresholds = RISK_THRESHOLDS,
) -> str:
    """Map a validated model score to a readable risk level."""

    score = validate_score(score)

    if score < thresholds.medium:
        return "Low Risk"

    if score < thresholds.high:
        return "Medium Risk"

    if score < thresholds.critical:
        return "High Risk"

    return "Critical Risk"


def classify_score(score: float, classification_threshold: float) -> int:
    """Convert a model score into a binary model classification."""

    score = validate_score(score)
    classification_threshold = validate_score(classification_threshold)

    return int(score >= classification_threshold)
