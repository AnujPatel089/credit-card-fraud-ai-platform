from pathlib import Path
from unittest.mock import patch

from fraud_platform.health import (
    ComponentHealth,
    HealthStatus,
    aggregate_health,
    build_application_health,
    check_dataset,
    check_required_file,
    check_shap,
)


def test_existing_required_file_is_healthy(
    tmp_path: Path,
) -> None:
    file_path = tmp_path / "model.pkl"
    file_path.write_bytes(b"model")

    result = check_required_file(
        "fraud_model",
        file_path,
    )

    assert result.status == HealthStatus.HEALTHY
    assert result.component == "fraud_model"
    assert result.message == "model.pkl is available."


def test_existing_required_file_accepts_string_path(
    tmp_path: Path,
) -> None:
    file_path = tmp_path / "model.pkl"
    file_path.write_bytes(b"model")

    result = check_required_file(
        "fraud_model",
        str(file_path),
    )

    assert result.status == HealthStatus.HEALTHY


def test_missing_required_file_is_unhealthy(
    tmp_path: Path,
) -> None:
    result = check_required_file(
        "fraud_model",
        tmp_path / "missing.pkl",
    )

    assert result.status == HealthStatus.UNHEALTHY
    assert result.component == "fraud_model"
    assert "missing" in result.message.lower()
    assert "missing.pkl" in result.message


def test_unreadable_required_file_is_unhealthy(
    tmp_path: Path,
) -> None:
    file_path = tmp_path / "model.pkl"
    file_path.write_bytes(b"model")

    with patch.object(
        Path,
        "open",
        side_effect=PermissionError("Access denied"),
    ):
        result = check_required_file(
            "fraud_model",
            file_path,
        )

    assert result.status == HealthStatus.UNHEALTHY
    assert result.component == "fraud_model"
    assert "not readable" in result.message.lower()
    assert "PermissionError" in result.message


def test_missing_dataset_is_degraded(
    tmp_path: Path,
) -> None:
    result = check_dataset(tmp_path / "missing.csv")

    assert result.status == HealthStatus.DEGRADED
    assert result.component == "analytics_dataset"
    assert "unavailable" in result.message.lower()


def test_missing_dataset_accepts_string_path(
    tmp_path: Path,
) -> None:
    result = check_dataset(str(tmp_path / "missing.csv"))

    assert result.status == HealthStatus.DEGRADED


def test_empty_dataset_is_degraded(
    tmp_path: Path,
) -> None:
    dataset_path = tmp_path / "dataset.csv"
    dataset_path.write_bytes(b"")

    result = check_dataset(dataset_path)

    assert result.status == HealthStatus.DEGRADED
    assert result.component == "analytics_dataset"
    assert result.message == "Analytics dataset is empty."


def test_available_dataset_is_healthy(
    tmp_path: Path,
) -> None:
    dataset_path = tmp_path / "dataset.csv"
    dataset_path.write_text(
        "amount,is_fraud\n100,0\n",
        encoding="utf-8",
    )

    result = check_dataset(dataset_path)

    assert result.status == HealthStatus.HEALTHY
    assert result.component == "analytics_dataset"
    assert result.message == "dataset.csv is available."


def test_missing_shap_is_degraded() -> None:
    result = check_shap(None)

    assert result.status == HealthStatus.DEGRADED
    assert result.component == "shap_explainer"
    assert "unavailable" in result.message.lower()


def test_available_shap_is_healthy() -> None:
    result = check_shap(object())

    assert result.status == HealthStatus.HEALTHY
    assert result.component == "shap_explainer"
    assert result.message == "SHAP explainability is available."


def test_aggregate_all_healthy() -> None:
    components = [
        ComponentHealth(
            component="model",
            status=HealthStatus.HEALTHY,
            message="Available",
        ),
        ComponentHealth(
            component="dataset",
            status=HealthStatus.HEALTHY,
            message="Available",
        ),
    ]

    health = aggregate_health(components)

    assert health.status == HealthStatus.HEALTHY
    assert health.is_operational is True
    assert health.components == tuple(components)


def test_aggregate_empty_components_is_healthy() -> None:
    health = aggregate_health([])

    assert health.status == HealthStatus.HEALTHY
    assert health.is_operational is True
    assert health.components == ()


def test_aggregate_degraded() -> None:
    health = aggregate_health(
        [
            ComponentHealth(
                component="model",
                status=HealthStatus.HEALTHY,
                message="Available",
            ),
            ComponentHealth(
                component="shap",
                status=HealthStatus.DEGRADED,
                message="Unavailable",
            ),
        ]
    )

    assert health.status == HealthStatus.DEGRADED
    assert health.is_operational is True


def test_aggregate_unhealthy() -> None:
    health = aggregate_health(
        [
            ComponentHealth(
                component="model",
                status=HealthStatus.UNHEALTHY,
                message="Missing",
            ),
            ComponentHealth(
                component="dataset",
                status=HealthStatus.HEALTHY,
                message="Available",
            ),
        ]
    )

    assert health.status == HealthStatus.UNHEALTHY
    assert health.is_operational is False


def test_unhealthy_takes_priority_over_degraded() -> None:
    health = aggregate_health(
        [
            ComponentHealth(
                component="model",
                status=HealthStatus.UNHEALTHY,
                message="Missing",
            ),
            ComponentHealth(
                component="dataset",
                status=HealthStatus.DEGRADED,
                message="Unavailable",
            ),
        ]
    )

    assert health.status == HealthStatus.UNHEALTHY
    assert health.is_operational is False


def test_build_application_health(
    tmp_path: Path,
) -> None:
    model_path = tmp_path / "model.pkl"
    columns_path = tmp_path / "columns.pkl"
    threshold_path = tmp_path / "threshold.pkl"
    metadata_path = tmp_path / "metadata.json"
    dataset_path = tmp_path / "dataset.csv"

    model_path.write_bytes(b"model")
    columns_path.write_bytes(b"columns")
    threshold_path.write_bytes(b"threshold")
    metadata_path.write_text(
        "{}",
        encoding="utf-8",
    )
    dataset_path.write_text(
        "amount,is_fraud\n100,0\n",
        encoding="utf-8",
    )

    health = build_application_health(
        model_path=model_path,
        columns_path=columns_path,
        threshold_path=threshold_path,
        metadata_path=metadata_path,
        dataset_path=dataset_path,
        explainer=object(),
    )

    assert health.status == HealthStatus.HEALTHY
    assert health.is_operational is True
    assert len(health.components) == 6

    component_names = {component.component for component in health.components}

    assert component_names == {
        "fraud_model",
        "model_columns",
        "classification_threshold",
        "model_metadata",
        "analytics_dataset",
        "shap_explainer",
    }


def test_build_application_health_reports_degraded_optional_components(
    tmp_path: Path,
) -> None:
    model_path = tmp_path / "model.pkl"
    columns_path = tmp_path / "columns.pkl"
    threshold_path = tmp_path / "threshold.pkl"
    metadata_path = tmp_path / "metadata.json"

    model_path.write_bytes(b"model")
    columns_path.write_bytes(b"columns")
    threshold_path.write_bytes(b"threshold")
    metadata_path.write_text(
        "{}",
        encoding="utf-8",
    )

    health = build_application_health(
        model_path=model_path,
        columns_path=columns_path,
        threshold_path=threshold_path,
        metadata_path=metadata_path,
        dataset_path=tmp_path / "missing-dataset.csv",
        explainer=None,
    )

    assert health.status == HealthStatus.DEGRADED
    assert health.is_operational is True


def test_build_application_health_reports_missing_required_artifact(
    tmp_path: Path,
) -> None:
    columns_path = tmp_path / "columns.pkl"
    threshold_path = tmp_path / "threshold.pkl"
    metadata_path = tmp_path / "metadata.json"
    dataset_path = tmp_path / "dataset.csv"

    columns_path.write_bytes(b"columns")
    threshold_path.write_bytes(b"threshold")
    metadata_path.write_text(
        "{}",
        encoding="utf-8",
    )
    dataset_path.write_text(
        "amount,is_fraud\n100,0\n",
        encoding="utf-8",
    )

    health = build_application_health(
        model_path=tmp_path / "missing-model.pkl",
        columns_path=columns_path,
        threshold_path=threshold_path,
        metadata_path=metadata_path,
        dataset_path=dataset_path,
        explainer=object(),
    )

    assert health.status == HealthStatus.UNHEALTHY
    assert health.is_operational is False
