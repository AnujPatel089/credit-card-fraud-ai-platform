import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import pytest

from fraud_platform.artifacts import calculate_sha256
from fraud_platform.inference import FraudInferenceService


class FakeModel:
    """Simple deterministic model used for inference tests."""

    def __init__(
        self,
        positive_probability: float = 0.75,
    ) -> None:
        self.positive_probability = positive_probability

    def predict_proba(
        self,
        input_data: pd.DataFrame,
    ) -> np.ndarray:
        row_count = len(input_data)

        positive = np.full(
            row_count,
            self.positive_probability,
        )
        negative = 1.0 - positive

        return np.column_stack(
            [
                negative,
                positive,
            ]
        )


class RaisingModel:
    """Model that raises an exception during prediction."""

    def predict_proba(
        self,
        input_data: pd.DataFrame,
    ) -> np.ndarray:
        raise RuntimeError("Model execution failed")


class FixedOutputModel:
    """Model that returns a predefined prediction output."""

    def __init__(
        self,
        output: Any,
    ) -> None:
        self.output = output

    def predict_proba(
        self,
        input_data: pd.DataFrame,
    ) -> Any:
        return self.output


class NonSizedColumns:
    """Artefact that cannot be measured with len()."""

    def __iter__(self):
        return iter(["amount"])


@pytest.fixture
def model_columns() -> list[str]:
    return [
        "amount",
        "transaction_hour",
        "foreign_transaction",
        "location_mismatch",
        "device_trust_score",
        "velocity_last_24h",
        "cardholder_age",
        "high_amount_flag",
        "night_transaction",
        "high_velocity_flag",
        "low_trust_device",
        "risk_score",
        "merchant_category_online",
        "merchant_category_retail",
    ]


@pytest.fixture
def valid_transaction() -> dict[str, Any]:
    return {
        "amount": 201.0,
        "transaction_hour": 2,
        "foreign_transaction": 1,
        "location_mismatch": 1,
        "device_trust_score": 0.29,
        "velocity_last_24h": 6,
        "cardholder_age": 35,
        "merchant_category": "retail",
    }


@pytest.fixture
def input_frame(
    valid_transaction: dict[str, Any],
) -> pd.DataFrame:
    return pd.DataFrame([valid_transaction])


def dump_valid_artifacts(
    tmp_path: Path,
    model_columns: list[str],
    *,
    model: Any | None = None,
    columns: Any | None = None,
    threshold: Any = 0.5,
) -> tuple[Path, Path, Path]:
    model_path = tmp_path / "model.pkl"
    columns_path = tmp_path / "columns.pkl"
    threshold_path = tmp_path / "threshold.pkl"

    joblib.dump(
        FakeModel() if model is None else model,
        model_path,
    )
    joblib.dump(
        model_columns if columns is None else columns,
        columns_path,
    )
    joblib.dump(
        threshold,
        threshold_path,
    )

    return (
        model_path,
        columns_path,
        threshold_path,
    )


def write_metadata(
    metadata_path: Path,
    model_path: Path,
    columns_path: Path,
    threshold_path: Path,
    *,
    model_file: str | None = None,
    columns_file: str | None = None,
    threshold_file: str | None = None,
) -> None:
    metadata = {
        "model_version": "test-v1",
        "model_file": model_file or model_path.name,
        "columns_file": columns_file or columns_path.name,
        "threshold_file": threshold_file or threshold_path.name,
        "model_sha256": calculate_sha256(model_path),
        "columns_sha256": calculate_sha256(columns_path),
        "threshold_sha256": calculate_sha256(threshold_path),
    }

    metadata_path.write_text(
        json.dumps(metadata),
        encoding="utf-8",
    )


def test_service_rejects_model_without_predict_proba(
    model_columns: list[str],
) -> None:
    with pytest.raises(
        TypeError,
        match="predict_proba",
    ):
        FraudInferenceService(
            model=object(),
            model_columns=model_columns,
            classification_threshold=0.5,
        )


@pytest.mark.parametrize(
    "threshold",
    [
        -0.01,
        1.01,
    ],
)
def test_service_rejects_invalid_threshold(
    model_columns: list[str],
    threshold: float,
) -> None:
    with pytest.raises(
        ValueError,
        match="between 0 and 1",
    ):
        FraudInferenceService(
            model=FakeModel(),
            model_columns=model_columns,
            classification_threshold=threshold,
        )


@pytest.mark.parametrize(
    "threshold",
    [
        0.0,
        1.0,
        "0.5",
    ],
)
def test_service_accepts_valid_threshold_boundaries(
    model_columns: list[str],
    threshold: float | str,
) -> None:
    service = FraudInferenceService(
        model=FakeModel(),
        model_columns=model_columns,
        classification_threshold=threshold,
    )

    assert service.classification_threshold == float(threshold)


def test_service_rejects_empty_model_columns() -> None:
    with pytest.raises(
        ValueError,
        match="cannot be empty",
    ):
        FraudInferenceService(
            model=FakeModel(),
            model_columns=[],
            classification_threshold=0.5,
        )


def test_prepare_model_input_aligns_columns(
    model_columns: list[str],
    valid_transaction: dict[str, Any],
) -> None:
    service = FraudInferenceService(
        model=FakeModel(),
        model_columns=model_columns,
        classification_threshold=0.5,
    )

    input_data = pd.DataFrame([valid_transaction])

    prepared = service.prepare_model_input(input_data)

    assert list(prepared.columns) == model_columns
    assert prepared.shape == (
        1,
        len(model_columns),
    )


def test_prepare_model_input_fills_missing_columns_with_zero(
    model_columns: list[str],
    input_frame: pd.DataFrame,
) -> None:
    service = FraudInferenceService(
        model=FakeModel(),
        model_columns=model_columns,
        classification_threshold=0.5,
    )

    prepared = service.prepare_model_input(input_frame)

    assert prepared["merchant_category_online"].iloc[0] == 0
    assert prepared["merchant_category_retail"].iloc[0] == 0


def test_prepare_model_input_rejects_non_dataframe(
    model_columns: list[str],
) -> None:
    service = FraudInferenceService(
        model=FakeModel(),
        model_columns=model_columns,
        classification_threshold=0.5,
    )

    with pytest.raises(
        TypeError,
        match="pandas DataFrame",
    ):
        service.prepare_model_input(
            {"amount": 100.0}  # type: ignore[arg-type]
        )


def test_prepare_model_input_rejects_empty_dataframe(
    model_columns: list[str],
) -> None:
    service = FraudInferenceService(
        model=FakeModel(),
        model_columns=model_columns,
        classification_threshold=0.5,
    )

    with pytest.raises(
        ValueError,
        match="cannot be empty",
    ):
        service.prepare_model_input(pd.DataFrame())


def test_predict_transaction_returns_structured_result(
    model_columns: list[str],
    valid_transaction: dict[str, Any],
) -> None:
    service = FraudInferenceService(
        model=FakeModel(positive_probability=0.75),
        model_columns=model_columns,
        classification_threshold=0.5,
    )

    result = service.predict_transaction(valid_transaction)

    assert result.model_score == pytest.approx(0.75)
    assert result.prediction == 1
    assert result.risk_level == "High Risk"
    assert result.risk_score == 9


def test_prediction_at_threshold_is_positive(
    model_columns: list[str],
    valid_transaction: dict[str, Any],
) -> None:
    service = FraudInferenceService(
        model=FakeModel(positive_probability=0.5),
        model_columns=model_columns,
        classification_threshold=0.5,
    )

    result = service.predict_transaction(valid_transaction)

    assert result.prediction == 1


def test_prediction_below_threshold_is_negative(
    model_columns: list[str],
    valid_transaction: dict[str, Any],
) -> None:
    service = FraudInferenceService(
        model=FakeModel(positive_probability=0.49),
        model_columns=model_columns,
        classification_threshold=0.5,
    )

    result = service.predict_transaction(valid_transaction)

    assert result.prediction == 0


def test_batch_probability_output_shape(
    model_columns: list[str],
    valid_transaction: dict[str, Any],
) -> None:
    service = FraudInferenceService(
        model=FakeModel(positive_probability=0.25),
        model_columns=model_columns,
        classification_threshold=0.5,
    )

    input_data = pd.DataFrame(
        [
            valid_transaction,
            valid_transaction,
        ]
    )

    probabilities = service.predict_probabilities(input_data)

    assert probabilities.shape == (2,)
    assert probabilities.tolist() == pytest.approx(
        [
            0.25,
            0.25,
        ]
    )


def test_prediction_failure_is_wrapped_in_runtime_error(
    model_columns: list[str],
    input_frame: pd.DataFrame,
) -> None:
    service = FraudInferenceService(
        model=RaisingModel(),
        model_columns=model_columns,
        classification_threshold=0.5,
    )

    with pytest.raises(
        RuntimeError,
        match="could not generate prediction probabilities",
    ) as error:
        service.predict_probabilities(input_frame)

    assert isinstance(
        error.value.__cause__,
        RuntimeError,
    )


@pytest.mark.parametrize(
    "output",
    [
        np.array([0.25, 0.75]),
        np.array(0.75),
    ],
)
def test_predict_probabilities_rejects_non_two_dimensional_output(
    model_columns: list[str],
    input_frame: pd.DataFrame,
    output: np.ndarray,
) -> None:
    service = FraudInferenceService(
        model=FixedOutputModel(output),
        model_columns=model_columns,
        classification_threshold=0.5,
    )

    with pytest.raises(
        ValueError,
        match="two-dimensional",
    ):
        service.predict_probabilities(input_frame)


def test_predict_probabilities_rejects_row_count_mismatch(
    model_columns: list[str],
    input_frame: pd.DataFrame,
) -> None:
    service = FraudInferenceService(
        model=FixedOutputModel(
            np.array(
                [
                    [0.25, 0.75],
                    [0.50, 0.50],
                ]
            )
        ),
        model_columns=model_columns,
        classification_threshold=0.5,
    )

    with pytest.raises(
        ValueError,
        match="row count",
    ):
        service.predict_probabilities(input_frame)


def test_predict_probabilities_rejects_missing_positive_class(
    model_columns: list[str],
    input_frame: pd.DataFrame,
) -> None:
    service = FraudInferenceService(
        model=FixedOutputModel(
            np.array(
                [
                    [1.0],
                ]
            )
        ),
        model_columns=model_columns,
        classification_threshold=0.5,
    )

    with pytest.raises(
        ValueError,
        match="positive-class probability",
    ):
        service.predict_probabilities(input_frame)


@pytest.mark.parametrize(
    "probability",
    [
        np.nan,
        np.inf,
        -np.inf,
    ],
)
def test_predict_probabilities_rejects_non_finite_scores(
    model_columns: list[str],
    input_frame: pd.DataFrame,
    probability: float,
) -> None:
    service = FraudInferenceService(
        model=FixedOutputModel(
            np.array(
                [
                    [0.5, probability],
                ]
            )
        ),
        model_columns=model_columns,
        classification_threshold=0.5,
    )

    with pytest.raises(
        ValueError,
        match="non-finite",
    ):
        service.predict_probabilities(input_frame)


@pytest.mark.parametrize(
    "probability",
    [
        -0.01,
        1.01,
    ],
)
def test_predict_probabilities_rejects_out_of_range_scores(
    model_columns: list[str],
    input_frame: pd.DataFrame,
    probability: float,
) -> None:
    service = FraudInferenceService(
        model=FixedOutputModel(
            np.array(
                [
                    [1.0 - probability, probability],
                ]
            )
        ),
        model_columns=model_columns,
        classification_threshold=0.5,
    )

    with pytest.raises(
        ValueError,
        match="outside the range 0 to 1",
    ):
        service.predict_probabilities(input_frame)


def test_missing_artifact_files_raise_clear_error(
    tmp_path: Path,
) -> None:
    with pytest.raises(
        FileNotFoundError,
        match="Required model artefacts are missing",
    ):
        FraudInferenceService.from_files(
            model_path=tmp_path / "missing-model.pkl",
            columns_path=tmp_path / "missing-columns.pkl",
            threshold_path=tmp_path / "missing-threshold.pkl",
        )


def test_missing_artifact_error_lists_each_missing_file(
    tmp_path: Path,
) -> None:
    with pytest.raises(FileNotFoundError) as error:
        FraudInferenceService.from_files(
            model_path=tmp_path / "missing-model.pkl",
            columns_path=tmp_path / "missing-columns.pkl",
            threshold_path=tmp_path / "missing-threshold.pkl",
        )

    message = str(error.value)

    assert "missing-model.pkl" in message
    assert "missing-columns.pkl" in message
    assert "missing-threshold.pkl" in message


def test_loading_without_metadata_succeeds(
    tmp_path: Path,
    model_columns: list[str],
) -> None:
    model_path, columns_path, threshold_path = dump_valid_artifacts(
        tmp_path,
        model_columns,
    )

    service = FraudInferenceService.from_files(
        model_path=model_path,
        columns_path=columns_path,
        threshold_path=threshold_path,
    )

    assert isinstance(
        service.model,
        FakeModel,
    )
    assert service.model_columns == model_columns
    assert service.classification_threshold == 0.5


def test_valid_metadata_allows_loading(
    tmp_path: Path,
    model_columns: list[str],
) -> None:
    model_path, columns_path, threshold_path = dump_valid_artifacts(
        tmp_path,
        model_columns,
    )
    metadata_path = tmp_path / "metadata.json"

    write_metadata(
        metadata_path,
        model_path,
        columns_path,
        threshold_path,
    )

    service = FraudInferenceService.from_files(
        model_path=model_path,
        columns_path=columns_path,
        threshold_path=threshold_path,
        metadata_path=metadata_path,
    )

    assert isinstance(
        service.model,
        FakeModel,
    )
    assert service.model_columns == model_columns
    assert service.classification_threshold == 0.5


def test_invalid_metadata_blocks_loading(
    tmp_path: Path,
) -> None:
    model_path = tmp_path / "model.pkl"
    columns_path = tmp_path / "columns.pkl"
    threshold_path = tmp_path / "threshold.pkl"
    metadata_path = tmp_path / "metadata.json"

    model_path.write_bytes(b"invalid model")
    columns_path.write_bytes(b"invalid columns")
    threshold_path.write_bytes(b"invalid threshold")

    metadata_path.write_text(
        """
        {
          "model_version": "test-v1",
          "model_file": "model.pkl",
          "columns_file": "columns.pkl",
          "threshold_file": "threshold.pkl",
          "model_sha256": "0000",
          "columns_sha256": "0000",
          "threshold_sha256": "0000"
        }
        """,
        encoding="utf-8",
    )

    with pytest.raises(
        ValueError,
        match="integrity validation failed",
    ):
        FraudInferenceService.from_files(
            model_path=model_path,
            columns_path=columns_path,
            threshold_path=threshold_path,
            metadata_path=metadata_path,
        )


@pytest.mark.parametrize(
    ("metadata_field", "filename"),
    [
        ("model_file", "different-model.pkl"),
        ("columns_file", "different-columns.pkl"),
        ("threshold_file", "different-threshold.pkl"),
    ],
)
def test_metadata_filename_mismatch_is_rejected(
    tmp_path: Path,
    model_columns: list[str],
    metadata_field: str,
    filename: str,
) -> None:
    model_path, columns_path, threshold_path = dump_valid_artifacts(
        tmp_path,
        model_columns,
    )
    metadata_path = tmp_path / "metadata.json"

    metadata = {
        "model_version": "test-v1",
        "model_file": model_path.name,
        "columns_file": columns_path.name,
        "threshold_file": threshold_path.name,
        "model_sha256": calculate_sha256(model_path),
        "columns_sha256": calculate_sha256(columns_path),
        "threshold_sha256": calculate_sha256(threshold_path),
    }
    metadata[metadata_field] = filename

    metadata_path.write_text(
        json.dumps(metadata),
        encoding="utf-8",
    )

    with pytest.raises(
        ValueError,
        match="does not match configured artefact names",
    ):
        FraudInferenceService.from_files(
            model_path=model_path,
            columns_path=columns_path,
            threshold_path=threshold_path,
            metadata_path=metadata_path,
        )


def test_missing_metadata_file_is_rejected(
    tmp_path: Path,
) -> None:
    model_path = tmp_path / "model.pkl"
    columns_path = tmp_path / "columns.pkl"
    threshold_path = tmp_path / "threshold.pkl"

    model_path.write_bytes(b"model")
    columns_path.write_bytes(b"columns")
    threshold_path.write_bytes(b"threshold")

    with pytest.raises(
        FileNotFoundError,
        match="Required model artefacts are missing",
    ):
        FraudInferenceService.from_files(
            model_path=model_path,
            columns_path=columns_path,
            threshold_path=threshold_path,
            metadata_path=tmp_path / "missing-metadata.json",
        )


def test_corrupt_model_artifact_raises_runtime_error(
    tmp_path: Path,
    model_columns: list[str],
) -> None:
    model_path = tmp_path / "model.pkl"
    columns_path = tmp_path / "columns.pkl"
    threshold_path = tmp_path / "threshold.pkl"

    model_path.write_bytes(b"not-a-valid-joblib-file")
    joblib.dump(
        model_columns,
        columns_path,
    )
    joblib.dump(
        0.5,
        threshold_path,
    )

    with pytest.raises(
        RuntimeError,
        match="could not be loaded",
    ) as error:
        FraudInferenceService.from_files(
            model_path=model_path,
            columns_path=columns_path,
            threshold_path=threshold_path,
        )

    assert error.value.__cause__ is not None


def test_corrupt_columns_artifact_raises_runtime_error(
    tmp_path: Path,
) -> None:
    model_path = tmp_path / "model.pkl"
    columns_path = tmp_path / "columns.pkl"
    threshold_path = tmp_path / "threshold.pkl"

    joblib.dump(
        FakeModel(),
        model_path,
    )
    columns_path.write_bytes(b"not-a-valid-joblib-file")
    joblib.dump(
        0.5,
        threshold_path,
    )

    with pytest.raises(
        RuntimeError,
        match="could not be loaded",
    ):
        FraudInferenceService.from_files(
            model_path=model_path,
            columns_path=columns_path,
            threshold_path=threshold_path,
        )


def test_corrupt_threshold_artifact_raises_runtime_error(
    tmp_path: Path,
    model_columns: list[str],
) -> None:
    model_path = tmp_path / "model.pkl"
    columns_path = tmp_path / "columns.pkl"
    threshold_path = tmp_path / "threshold.pkl"

    joblib.dump(
        FakeModel(),
        model_path,
    )
    joblib.dump(
        model_columns,
        columns_path,
    )
    threshold_path.write_bytes(b"not-a-valid-joblib-file")

    with pytest.raises(
        RuntimeError,
        match="could not be loaded",
    ):
        FraudInferenceService.from_files(
            model_path=model_path,
            columns_path=columns_path,
            threshold_path=threshold_path,
        )


def test_non_sized_model_columns_reach_service_validation(
    tmp_path: Path,
    model_columns: list[str],
) -> None:
    model_path, columns_path, threshold_path = dump_valid_artifacts(
        tmp_path,
        model_columns,
        columns=NonSizedColumns(),
    )

    service = FraudInferenceService.from_files(
        model_path=model_path,
        columns_path=columns_path,
        threshold_path=threshold_path,
    )

    assert service.model_columns == ["amount"]


def test_loaded_model_without_predict_proba_is_rejected(
    tmp_path: Path,
    model_columns: list[str],
) -> None:
    model_path, columns_path, threshold_path = dump_valid_artifacts(
        tmp_path,
        model_columns,
        model=object(),
    )

    with pytest.raises(
        TypeError,
        match="predict_proba",
    ):
        FraudInferenceService.from_files(
            model_path=model_path,
            columns_path=columns_path,
            threshold_path=threshold_path,
        )


def test_loaded_empty_columns_are_rejected(
    tmp_path: Path,
    model_columns: list[str],
) -> None:
    model_path, columns_path, threshold_path = dump_valid_artifacts(
        tmp_path,
        model_columns,
        columns=[],
    )

    with pytest.raises(
        ValueError,
        match="cannot be empty",
    ):
        FraudInferenceService.from_files(
            model_path=model_path,
            columns_path=columns_path,
            threshold_path=threshold_path,
        )


def test_loaded_invalid_threshold_is_rejected(
    tmp_path: Path,
    model_columns: list[str],
) -> None:
    model_path, columns_path, threshold_path = dump_valid_artifacts(
        tmp_path,
        model_columns,
        threshold=1.5,
    )

    with pytest.raises(
        ValueError,
        match="between 0 and 1",
    ):
        FraudInferenceService.from_files(
            model_path=model_path,
            columns_path=columns_path,
            threshold_path=threshold_path,
        )
