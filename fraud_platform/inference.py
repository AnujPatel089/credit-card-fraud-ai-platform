"""Model artefact loading and fraud-model inference."""

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import joblib
import numpy as np
import pandas as pd

from fraud_platform.artifacts import (
    load_artifact_metadata,
    validate_artifact_integrity,
)
from fraud_platform.features import build_input_frame
from fraud_platform.logging_config import log_event
from fraud_platform.risk import classify_score, get_risk_level
from fraud_platform.schemas import TransactionInput

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PredictionResult:
    """Structured result returned by the inference service."""

    model_score: float
    prediction: int
    risk_level: str
    risk_score: int


class FraudInferenceService:
    """Load trusted model artefacts and perform fraud inference."""

    def __init__(
        self,
        model: Any,
        model_columns: Sequence[str],
        classification_threshold: float,
    ) -> None:
        if not hasattr(model, "predict_proba"):
            raise TypeError("The loaded model must provide a predict_proba method.")

        columns = list(model_columns)

        if not columns:
            raise ValueError("Model columns cannot be empty.")

        threshold = float(classification_threshold)

        if not 0.0 <= threshold <= 1.0:
            raise ValueError("Classification threshold must be between 0 and 1.")

        self.model = model
        self.model_columns = columns
        self.classification_threshold = threshold

    @classmethod
    def from_files(
        cls,
        model_path: str | Path,
        columns_path: str | Path,
        threshold_path: str | Path,
        metadata_path: str | Path | None = None,
    ) -> "FraudInferenceService":
        """Validate and load model artefacts from controlled paths."""

        resolved_model_path = Path(model_path)

        resolved_columns_path = Path(columns_path)

        resolved_threshold_path = Path(threshold_path)

        resolved_metadata_path = (
            Path(metadata_path) if metadata_path is not None else None
        )

        required_paths = {
            "model": resolved_model_path,
            "model columns": (resolved_columns_path),
            "classification threshold": (resolved_threshold_path),
        }

        if resolved_metadata_path is not None:
            required_paths["model metadata"] = resolved_metadata_path

        missing_paths = [
            f"{name}: {path}"
            for name, path in required_paths.items()
            if not path.is_file()
        ]

        if missing_paths:
            log_event(
                logger,
                logging.ERROR,
                "Required model artefacts are missing",
                missing_artifact_count=len(missing_paths),
            )

            raise FileNotFoundError(
                "Required model artefacts are missing: " + "; ".join(missing_paths)
            )

        if resolved_metadata_path is not None:
            try:
                metadata = load_artifact_metadata(resolved_metadata_path)

                expected_names = {
                    "model": metadata.model_file,
                    "model columns": (metadata.columns_file),
                    "classification threshold": (metadata.threshold_file),
                }

                configured_names = {
                    "model": (resolved_model_path.name),
                    "model columns": (resolved_columns_path.name),
                    "classification threshold": (resolved_threshold_path.name),
                }

                mismatched_names = [
                    name
                    for name, expected_name in expected_names.items()
                    if configured_names[name] != expected_name
                ]

                if mismatched_names:
                    raise ValueError(
                        "Model metadata does not match configured "
                        "artefact names: " + ", ".join(sorted(mismatched_names))
                    )

                validate_artifact_integrity(
                    metadata=metadata,
                    artefact_directory=(resolved_metadata_path.parent),
                )

            except Exception as error:
                log_event(
                    logger,
                    logging.ERROR,
                    "Model artefact integrity validation failed",
                    error_type=type(error).__name__,
                )

                raise

            log_event(
                logger,
                logging.INFO,
                "Model artefact integrity validated",
                model_version=(metadata.model_version),
            )

        log_event(
            logger,
            logging.INFO,
            "Loading model artefacts",
            model_file=(resolved_model_path.name),
            columns_file=(resolved_columns_path.name),
            threshold_file=(resolved_threshold_path.name),
        )

        try:
            model = joblib.load(resolved_model_path)

            model_columns = joblib.load(resolved_columns_path)

            threshold = joblib.load(resolved_threshold_path)

        except Exception as error:
            log_event(
                logger,
                logging.ERROR,
                "Model artefact loading failed",
                error_type=type(error).__name__,
            )

            raise RuntimeError(
                "One or more model artefacts could not be loaded."
            ) from error

        try:
            model_column_count = len(model_columns)

        except TypeError:
            model_column_count = 0

        log_event(
            logger,
            logging.INFO,
            "Model artefacts loaded successfully",
            model_type=type(model).__name__,
            model_column_count=(model_column_count),
            classification_threshold=float(threshold),
        )

        return cls(
            model=model,
            model_columns=model_columns,
            classification_threshold=threshold,
        )

    def prepare_model_input(
        self,
        input_data: pd.DataFrame,
    ) -> pd.DataFrame:
        """Encode input and align it with trained model columns."""

        if not isinstance(
            input_data,
            pd.DataFrame,
        ):
            raise TypeError("Model input must be a pandas DataFrame.")

        if input_data.empty:
            raise ValueError("Model input cannot be empty.")

        encoded_input = pd.get_dummies(
            input_data,
            drop_first=True,
        )

        prepared_input = encoded_input.reindex(
            columns=self.model_columns,
            fill_value=0,
        )

        return prepared_input

    def predict_transaction(
        self,
        transaction: (TransactionInput | Mapping[str, Any]),
    ) -> PredictionResult:
        """Validate and score one raw transaction."""

        input_data = build_input_frame(transaction)

        raw_risk_score = cast(
            Any,
            input_data.loc[
                0,
                "risk_score",
            ],
        )

        risk_score = int(raw_risk_score)

        probabilities = self.predict_probabilities(input_data)

        model_score = float(probabilities[0])

        prediction = classify_score(
            model_score,
            self.classification_threshold,
        )

        risk_level = get_risk_level(model_score)

        log_event(
            logger,
            logging.INFO,
            "Transaction prediction completed",
            prediction=prediction,
            risk_level=risk_level,
            classification_threshold=(self.classification_threshold),
        )

        return PredictionResult(
            model_score=model_score,
            prediction=prediction,
            risk_level=risk_level,
            risk_score=risk_score,
        )

    def predict_probabilities(
        self,
        input_data: pd.DataFrame,
    ) -> np.ndarray:
        """Return positive-class scores for transactions."""

        prepared_input = self.prepare_model_input(input_data)

        try:
            probabilities = np.asarray(self.model.predict_proba(prepared_input))

        except Exception as error:
            log_event(
                logger,
                logging.ERROR,
                "Model probability prediction failed",
                error_type=type(error).__name__,
                input_row_count=len(input_data),
            )

            raise RuntimeError(
                "The model could not generate prediction probabilities."
            ) from error

        if probabilities.ndim != 2:
            raise ValueError("Model predict_proba output must be two-dimensional.")

        if probabilities.shape[0] != len(input_data):
            raise ValueError("Model output row count does not match input row count.")

        if probabilities.shape[1] < 2:
            raise ValueError("Model output must include a positive-class probability.")

        positive_scores = probabilities[
            :,
            1,
        ].astype(float)

        if not np.isfinite(positive_scores).all():
            raise ValueError("Model returned non-finite probability values.")

        if (positive_scores < 0.0).any() or (positive_scores > 1.0).any():
            raise ValueError("Model returned probabilities outside the range 0 to 1.")

        return positive_scores
