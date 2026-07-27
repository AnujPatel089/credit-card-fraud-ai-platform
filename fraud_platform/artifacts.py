"""Model artefact metadata and integrity validation."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class ArtifactMetadata:
    """Validated metadata describing trusted model artefacts."""

    model_version: str
    model_file: str
    columns_file: str
    threshold_file: str
    model_sha256: str
    columns_sha256: str
    threshold_sha256: str

    @classmethod
    def from_dict(
        cls,
        data: dict[str, Any],
    ) -> "ArtifactMetadata":
        """Build metadata from a JSON-compatible dictionary."""

        required_fields = {
            "model_version",
            "model_file",
            "columns_file",
            "threshold_file",
            "model_sha256",
            "columns_sha256",
            "threshold_sha256",
        }

        missing_fields = required_fields.difference(data)

        if missing_fields:
            raise ValueError(
                "Metadata is missing required fields: "
                + ", ".join(sorted(missing_fields))
            )

        return cls(
            model_version=str(data["model_version"]),
            model_file=str(data["model_file"]),
            columns_file=str(data["columns_file"]),
            threshold_file=str(data["threshold_file"]),
            model_sha256=str(data["model_sha256"]),
            columns_sha256=str(data["columns_sha256"]),
            threshold_sha256=str(data["threshold_sha256"]),
        )


def calculate_sha256(
    file_path: str | Path,
    chunk_size: int = 1024 * 1024,
) -> str:
    """Calculate the SHA-256 checksum of a file."""

    path = Path(file_path)

    if not path.is_file():
        raise FileNotFoundError(
            f"Cannot calculate checksum; file does not exist: {path}"
        )

    digest = hashlib.sha256()

    with path.open("rb") as file:
        while chunk := file.read(chunk_size):
            digest.update(chunk)

    return digest.hexdigest()


def load_artifact_metadata(
    metadata_path: str | Path,
) -> ArtifactMetadata:
    """Load and validate artefact metadata from JSON."""

    path = Path(metadata_path)

    if not path.is_file():
        raise FileNotFoundError(f"Model metadata file is missing: {path}")

    try:
        with path.open(
            "r",
            encoding="utf-8",
        ) as metadata_file:
            raw_metadata = json.load(metadata_file)

    except json.JSONDecodeError as error:
        raise ValueError("Model metadata contains invalid JSON.") from error

    if not isinstance(raw_metadata, dict):
        raise ValueError("Model metadata must contain a JSON object.")

    return ArtifactMetadata.from_dict(raw_metadata)


def validate_artifact_integrity(
    metadata: ArtifactMetadata,
    artefact_directory: str | Path,
) -> None:
    """Validate model artefact files against metadata checksums."""

    directory = Path(artefact_directory)

    expected_files = {
        metadata.model_file: metadata.model_sha256,
        metadata.columns_file: metadata.columns_sha256,
        metadata.threshold_file: metadata.threshold_sha256,
    }

    failures: list[str] = []

    for filename, expected_checksum in expected_files.items():
        file_path = directory / filename

        if not file_path.is_file():
            failures.append(f"Missing artefact: {filename}")
            continue

        actual_checksum = calculate_sha256(file_path)

        if actual_checksum.lower() != expected_checksum.lower():
            failures.append(f"Checksum mismatch: {filename}")

    if failures:
        raise ValueError(
            "Model artefact integrity validation failed: " + "; ".join(failures)
        )
