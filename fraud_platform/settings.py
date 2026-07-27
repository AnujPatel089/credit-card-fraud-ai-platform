"""Typed runtime settings for the fraud platform."""

import logging
import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from dotenv import dotenv_values

SUPPORTED_LOG_LEVELS = {
    "CRITICAL": logging.CRITICAL,
    "ERROR": logging.ERROR,
    "WARNING": logging.WARNING,
    "INFO": logging.INFO,
    "DEBUG": logging.DEBUG,
}


def parse_boolean(
    value: str | None,
    default: bool,
) -> bool:
    """Parse a boolean configuration value."""

    if value is None:
        return default

    normalised_value = value.strip().lower()

    truthy_values = {
        "1",
        "true",
        "yes",
        "on",
    }

    falsy_values = {
        "0",
        "false",
        "no",
        "off",
    }

    if normalised_value in truthy_values:
        return True

    if normalised_value in falsy_values:
        return False

    raise ValueError(f"Invalid boolean value: {value}")


def parse_log_level(
    value: str | None,
) -> int:
    """Parse a supported logging level."""

    level_name = (value or "INFO").strip().upper()

    if level_name not in SUPPORTED_LOG_LEVELS:
        raise ValueError(
            "Unsupported log level. Expected one of: " + ", ".join(SUPPORTED_LOG_LEVELS)
        )

    return SUPPORTED_LOG_LEVELS[level_name]


def get_setting(
    name: str,
    env_values: Mapping[str, str | None],
    default: str,
) -> str:
    """Return a real environment value, .env value, or default."""

    environment_value = os.getenv(name)

    if environment_value is not None:
        return environment_value

    env_file_value = env_values.get(name)

    if env_file_value is not None:
        return env_file_value

    return default


def resolve_path(
    value: str,
    base_dir: Path,
) -> Path:
    """Resolve relative configuration paths from the repository root."""

    path = Path(value)

    if path.is_absolute():
        return path

    return base_dir / path


@dataclass(frozen=True)
class ApplicationSettings:
    """Runtime configuration for the application."""

    base_dir: Path
    application_name: str
    model_path: Path
    columns_path: Path
    threshold_path: Path
    metadata_path: Path
    dataset_path: Path
    log_level: int
    enable_shap: bool
    enable_analytics: bool
    enable_simulation: bool

    @classmethod
    def from_environment(
        cls,
        base_dir: str | Path | None = None,
        env_file: str | Path | None = None,
    ) -> "ApplicationSettings":
        """Load settings from real environment variables and a .env file."""

        resolved_base_dir = Path(
            base_dir if base_dir is not None else Path(__file__).resolve().parents[1]
        ).resolve()

        resolved_env_file = Path(
            env_file if env_file is not None else resolved_base_dir / ".env"
        )

        env_values: dict[str, str | None] = {}

        if resolved_env_file.is_file():
            env_values = dict(dotenv_values(resolved_env_file))

        model_directory = resolve_path(
            get_setting(
                "FRAUD_MODEL_DIR",
                env_values,
                str(resolved_base_dir / "models"),
            ),
            resolved_base_dir,
        )

        dataset_path = resolve_path(
            get_setting(
                "FRAUD_DATASET_PATH",
                env_values,
                str(resolved_base_dir / "data" / "raw" / "credit_card_fraud_10k.csv"),
            ),
            resolved_base_dir,
        )

        application_name = get_setting(
            "FRAUD_APPLICATION_NAME",
            env_values,
            "credit-card-fraud-ai-platform",
        )

        model_file = get_setting(
            "FRAUD_MODEL_FILE",
            env_values,
            "fraud_model.pkl",
        )

        columns_file = get_setting(
            "FRAUD_COLUMNS_FILE",
            env_values,
            "model_columns.pkl",
        )

        threshold_file = get_setting(
            "FRAUD_THRESHOLD_FILE",
            env_values,
            "best_threshold.pkl",
        )

        metadata_file = get_setting(
            "FRAUD_METADATA_FILE",
            env_values,
            "metadata.json",
        )

        log_level = parse_log_level(
            get_setting(
                "FRAUD_LOG_LEVEL",
                env_values,
                "INFO",
            )
        )

        enable_shap = parse_boolean(
            get_setting(
                "FRAUD_ENABLE_SHAP",
                env_values,
                "true",
            ),
            default=True,
        )

        enable_analytics = parse_boolean(
            get_setting(
                "FRAUD_ENABLE_ANALYTICS",
                env_values,
                "true",
            ),
            default=True,
        )

        enable_simulation = parse_boolean(
            get_setting(
                "FRAUD_ENABLE_SIMULATION",
                env_values,
                "true",
            ),
            default=True,
        )

        return cls(
            base_dir=resolved_base_dir,
            application_name=application_name,
            model_path=(model_directory / model_file),
            columns_path=(model_directory / columns_file),
            threshold_path=(model_directory / threshold_file),
            metadata_path=(model_directory / metadata_file),
            dataset_path=dataset_path,
            log_level=log_level,
            enable_shap=enable_shap,
            enable_analytics=enable_analytics,
            enable_simulation=enable_simulation,
        )
