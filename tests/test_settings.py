import logging
from pathlib import Path

import pytest

from fraud_platform.settings import (
    ApplicationSettings,
    parse_boolean,
    parse_log_level,
)


@pytest.mark.parametrize(
    "value",
    [
        "1",
        "true",
        "TRUE",
        "yes",
        "on",
    ],
)
def test_parse_boolean_true(
    value: str,
) -> None:
    assert (
        parse_boolean(
            value,
            default=False,
        )
        is True
    )


@pytest.mark.parametrize(
    "value",
    [
        "0",
        "false",
        "FALSE",
        "no",
        "off",
    ],
)
def test_parse_boolean_false(
    value: str,
) -> None:
    assert (
        parse_boolean(
            value,
            default=True,
        )
        is False
    )


def test_parse_boolean_uses_default() -> None:
    assert (
        parse_boolean(
            None,
            default=True,
        )
        is True
    )


def test_parse_boolean_rejects_invalid_value() -> None:
    with pytest.raises(
        ValueError,
        match="Invalid boolean value",
    ):
        parse_boolean(
            "sometimes",
            default=True,
        )


def test_parse_log_level_defaults_to_info() -> None:
    assert parse_log_level(None) == logging.INFO


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("DEBUG", logging.DEBUG),
        ("INFO", logging.INFO),
        ("WARNING", logging.WARNING),
        ("ERROR", logging.ERROR),
        ("CRITICAL", logging.CRITICAL),
    ],
)
def test_parse_log_level(
    value: str,
    expected: int,
) -> None:
    assert parse_log_level(value) == expected


def test_invalid_log_level_is_rejected() -> None:
    with pytest.raises(
        ValueError,
        match="Unsupported log level",
    ):
        parse_log_level("VERBOSE")


def test_default_application_settings(
    tmp_path: Path,
    monkeypatch,
) -> None:
    environment_variables = [
        "FRAUD_APPLICATION_NAME",
        "FRAUD_MODEL_DIR",
        "FRAUD_MODEL_FILE",
        "FRAUD_COLUMNS_FILE",
        "FRAUD_THRESHOLD_FILE",
        "FRAUD_METADATA_FILE",
        "FRAUD_DATASET_PATH",
        "FRAUD_LOG_LEVEL",
        "FRAUD_ENABLE_SHAP",
        "FRAUD_ENABLE_ANALYTICS",
        "FRAUD_ENABLE_SIMULATION",
    ]

    for variable in environment_variables:
        monkeypatch.delenv(
            variable,
            raising=False,
        )

    settings = ApplicationSettings.from_environment(
        base_dir=tmp_path,
        env_file=tmp_path / "missing.env",
    )

    assert settings.application_name == ("credit-card-fraud-ai-platform")

    assert settings.model_path == (tmp_path / "models" / "fraud_model.pkl")

    assert settings.columns_path == (tmp_path / "models" / "model_columns.pkl")

    assert settings.threshold_path == (tmp_path / "models" / "best_threshold.pkl")

    assert settings.metadata_path == (tmp_path / "models" / "metadata.json")

    assert settings.dataset_path == (
        tmp_path / "data" / "raw" / "credit_card_fraud_10k.csv"
    )

    assert settings.log_level == logging.INFO
    assert settings.enable_shap is True
    assert settings.enable_analytics is True
    assert settings.enable_simulation is True


def test_environment_overrides_settings(
    tmp_path: Path,
    monkeypatch,
) -> None:
    custom_model_dir = tmp_path / "custom-models"

    custom_dataset = tmp_path / "custom-data.csv"

    monkeypatch.setenv(
        "FRAUD_APPLICATION_NAME",
        "fraud-platform-test",
    )

    monkeypatch.setenv(
        "FRAUD_MODEL_DIR",
        str(custom_model_dir),
    )

    monkeypatch.setenv(
        "FRAUD_MODEL_FILE",
        "custom-model.pkl",
    )

    monkeypatch.setenv(
        "FRAUD_COLUMNS_FILE",
        "custom-columns.pkl",
    )

    monkeypatch.setenv(
        "FRAUD_THRESHOLD_FILE",
        "custom-threshold.pkl",
    )

    monkeypatch.setenv(
        "FRAUD_METADATA_FILE",
        "custom-metadata.json",
    )

    monkeypatch.setenv(
        "FRAUD_DATASET_PATH",
        str(custom_dataset),
    )

    monkeypatch.setenv(
        "FRAUD_LOG_LEVEL",
        "DEBUG",
    )

    monkeypatch.setenv(
        "FRAUD_ENABLE_SHAP",
        "false",
    )

    monkeypatch.setenv(
        "FRAUD_ENABLE_ANALYTICS",
        "0",
    )

    monkeypatch.setenv(
        "FRAUD_ENABLE_SIMULATION",
        "no",
    )

    settings = ApplicationSettings.from_environment(
        base_dir=tmp_path,
        env_file=tmp_path / "missing.env",
    )

    assert settings.application_name == ("fraud-platform-test")

    assert settings.model_path == (custom_model_dir / "custom-model.pkl")

    assert settings.columns_path == (custom_model_dir / "custom-columns.pkl")

    assert settings.threshold_path == (custom_model_dir / "custom-threshold.pkl")

    assert settings.metadata_path == (custom_model_dir / "custom-metadata.json")

    assert settings.dataset_path == custom_dataset
    assert settings.log_level == logging.DEBUG
    assert settings.enable_shap is False
    assert settings.enable_analytics is False
    assert settings.enable_simulation is False


def test_settings_load_values_from_env_file(
    tmp_path: Path,
    monkeypatch,
) -> None:
    env_path = tmp_path / ".env"

    env_path.write_text(
        "\n".join(
            [
                "FRAUD_APPLICATION_NAME=env-file-app",
                "FRAUD_LOG_LEVEL=DEBUG",
                "FRAUD_MODEL_DIR=custom-models",
                "FRAUD_MODEL_FILE=env-model.pkl",
                "FRAUD_COLUMNS_FILE=env-columns.pkl",
                "FRAUD_THRESHOLD_FILE=env-threshold.pkl",
                "FRAUD_METADATA_FILE=env-metadata.json",
                "FRAUD_DATASET_PATH=custom-data/data.csv",
                "FRAUD_ENABLE_SHAP=false",
                "FRAUD_ENABLE_ANALYTICS=no",
                "FRAUD_ENABLE_SIMULATION=0",
            ]
        ),
        encoding="utf-8",
    )

    environment_variables = [
        "FRAUD_APPLICATION_NAME",
        "FRAUD_LOG_LEVEL",
        "FRAUD_MODEL_DIR",
        "FRAUD_MODEL_FILE",
        "FRAUD_COLUMNS_FILE",
        "FRAUD_THRESHOLD_FILE",
        "FRAUD_METADATA_FILE",
        "FRAUD_DATASET_PATH",
        "FRAUD_ENABLE_SHAP",
        "FRAUD_ENABLE_ANALYTICS",
        "FRAUD_ENABLE_SIMULATION",
    ]

    for variable in environment_variables:
        monkeypatch.delenv(
            variable,
            raising=False,
        )

    settings = ApplicationSettings.from_environment(
        base_dir=tmp_path,
        env_file=env_path,
    )

    assert settings.application_name == ("env-file-app")

    assert settings.log_level == logging.DEBUG

    assert settings.model_path == (tmp_path / "custom-models" / "env-model.pkl")

    assert settings.columns_path == (tmp_path / "custom-models" / "env-columns.pkl")

    assert settings.threshold_path == (tmp_path / "custom-models" / "env-threshold.pkl")

    assert settings.metadata_path == (tmp_path / "custom-models" / "env-metadata.json")

    assert settings.dataset_path == (tmp_path / "custom-data" / "data.csv")

    assert settings.enable_shap is False
    assert settings.enable_analytics is False
    assert settings.enable_simulation is False


def test_existing_environment_overrides_env_file(
    tmp_path: Path,
    monkeypatch,
) -> None:
    env_path = tmp_path / ".env"

    env_path.write_text(
        "\n".join(
            [
                "FRAUD_APPLICATION_NAME=env-file-app",
                "FRAUD_LOG_LEVEL=INFO",
                "FRAUD_ENABLE_SHAP=false",
            ]
        ),
        encoding="utf-8",
    )

    monkeypatch.setenv(
        "FRAUD_APPLICATION_NAME",
        "real-environment-app",
    )

    monkeypatch.setenv(
        "FRAUD_LOG_LEVEL",
        "ERROR",
    )

    monkeypatch.setenv(
        "FRAUD_ENABLE_SHAP",
        "true",
    )

    settings = ApplicationSettings.from_environment(
        base_dir=tmp_path,
        env_file=env_path,
    )

    assert settings.application_name == ("real-environment-app")

    assert settings.log_level == logging.ERROR
    assert settings.enable_shap is True


def test_missing_env_file_uses_defaults(
    tmp_path: Path,
    monkeypatch,
) -> None:
    environment_variables = [
        "FRAUD_APPLICATION_NAME",
        "FRAUD_LOG_LEVEL",
        "FRAUD_MODEL_DIR",
        "FRAUD_MODEL_FILE",
        "FRAUD_COLUMNS_FILE",
        "FRAUD_THRESHOLD_FILE",
        "FRAUD_METADATA_FILE",
        "FRAUD_DATASET_PATH",
        "FRAUD_ENABLE_SHAP",
        "FRAUD_ENABLE_ANALYTICS",
        "FRAUD_ENABLE_SIMULATION",
    ]

    for variable in environment_variables:
        monkeypatch.delenv(
            variable,
            raising=False,
        )

    settings = ApplicationSettings.from_environment(
        base_dir=tmp_path,
        env_file=tmp_path / "missing.env",
    )

    assert settings.application_name == ("credit-card-fraud-ai-platform")

    assert settings.log_level == logging.INFO
    assert settings.enable_shap is True
    assert settings.enable_analytics is True
    assert settings.enable_simulation is True


def test_absolute_env_paths_are_preserved(
    tmp_path: Path,
    monkeypatch,
) -> None:
    absolute_model_dir = (tmp_path / "external-models").resolve()

    absolute_dataset_path = (tmp_path / "external-data.csv").resolve()

    monkeypatch.setenv(
        "FRAUD_MODEL_DIR",
        str(absolute_model_dir),
    )

    monkeypatch.setenv(
        "FRAUD_DATASET_PATH",
        str(absolute_dataset_path),
    )

    settings = ApplicationSettings.from_environment(
        base_dir=tmp_path,
        env_file=tmp_path / "missing.env",
    )

    assert settings.model_path == (absolute_model_dir / "fraud_model.pkl")

    assert settings.dataset_path == absolute_dataset_path
