import pytest

from fraud_platform.risk import classify_score, get_risk_level


@pytest.mark.parametrize(
    ("score", "expected"),
    [
        (0.0, "Low Risk"),
        (0.2999, "Low Risk"),
        (0.30, "Medium Risk"),
        (0.5999, "Medium Risk"),
        (0.60, "High Risk"),
        (0.8499, "High Risk"),
        (0.85, "Critical Risk"),
        (1.0, "Critical Risk"),
    ],
)
def test_risk_level_boundaries(score: float, expected: str) -> None:
    assert get_risk_level(score) == expected


@pytest.mark.parametrize("score", [-0.01, 1.01])
def test_invalid_risk_score_raises_error(score: float) -> None:
    with pytest.raises(ValueError):
        get_risk_level(score)


def test_classification_threshold_boundary() -> None:
    assert classify_score(0.49, 0.50) == 0
    assert classify_score(0.50, 0.50) == 1
