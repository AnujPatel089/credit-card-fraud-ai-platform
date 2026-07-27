"""Application health-check utilities."""

from collections.abc import Iterable
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path


class HealthStatus(StrEnum):
    """Supported health-check states."""

    HEALTHY = "healthy"
    DEGRADED = "degraded"
    UNHEALTHY = "unhealthy"


@dataclass(frozen=True)
class ComponentHealth:
    """Health information for one application component."""

    component: str
    status: HealthStatus
    message: str


@dataclass(frozen=True)
class ApplicationHealth:
    """Aggregated health information for the application."""

    status: HealthStatus
    components: tuple[ComponentHealth, ...]

    @property
    def is_operational(self) -> bool:
        """Return whether predictions can still be served."""

        return self.status != HealthStatus.UNHEALTHY


def check_required_file(
    component: str,
    file_path: str | Path,
) -> ComponentHealth:
    """Check whether a required file exists and is readable."""

    path = Path(file_path)

    if not path.is_file():
        return ComponentHealth(
            component=component,
            status=HealthStatus.UNHEALTHY,
            message=f"Required file is missing: {path.name}",
        )

    try:
        with path.open("rb") as file:
            file.read(1)

    except OSError as error:
        return ComponentHealth(
            component=component,
            status=HealthStatus.UNHEALTHY,
            message=(f"Required file is not readable: {type(error).__name__}"),
        )

    return ComponentHealth(
        component=component,
        status=HealthStatus.HEALTHY,
        message=f"{path.name} is available.",
    )


def check_dataset(
    dataset_path: str | Path,
) -> ComponentHealth:
    """Check whether the analytics dataset is available."""

    path = Path(dataset_path)

    if not path.is_file():
        return ComponentHealth(
            component="analytics_dataset",
            status=HealthStatus.DEGRADED,
            message=("Analytics dataset is unavailable. Prediction can still operate."),
        )

    if path.stat().st_size == 0:
        return ComponentHealth(
            component="analytics_dataset",
            status=HealthStatus.DEGRADED,
            message="Analytics dataset is empty.",
        )

    return ComponentHealth(
        component="analytics_dataset",
        status=HealthStatus.HEALTHY,
        message=f"{path.name} is available.",
    )


def check_shap(
    explainer: object | None,
) -> ComponentHealth:
    """Check whether SHAP explainability is available."""

    if explainer is None:
        return ComponentHealth(
            component="shap_explainer",
            status=HealthStatus.DEGRADED,
            message=(
                "SHAP explainability is unavailable. Prediction can still operate."
            ),
        )

    return ComponentHealth(
        component="shap_explainer",
        status=HealthStatus.HEALTHY,
        message="SHAP explainability is available.",
    )


def aggregate_health(
    components: Iterable[ComponentHealth],
) -> ApplicationHealth:
    """Aggregate individual component states."""

    component_results = tuple(components)

    statuses = {component.status for component in component_results}

    if HealthStatus.UNHEALTHY in statuses:
        overall_status = HealthStatus.UNHEALTHY

    elif HealthStatus.DEGRADED in statuses:
        overall_status = HealthStatus.DEGRADED

    else:
        overall_status = HealthStatus.HEALTHY

    return ApplicationHealth(
        status=overall_status,
        components=component_results,
    )


def build_application_health(
    model_path: str | Path,
    columns_path: str | Path,
    threshold_path: str | Path,
    metadata_path: str | Path,
    dataset_path: str | Path,
    explainer: object | None,
) -> ApplicationHealth:
    """Build the current application health report."""

    components = [
        check_required_file(
            "fraud_model",
            model_path,
        ),
        check_required_file(
            "model_columns",
            columns_path,
        ),
        check_required_file(
            "classification_threshold",
            threshold_path,
        ),
        check_required_file(
            "model_metadata",
            metadata_path,
        ),
        check_dataset(
            dataset_path,
        ),
        check_shap(
            explainer,
        ),
    ]

    return aggregate_health(components)
