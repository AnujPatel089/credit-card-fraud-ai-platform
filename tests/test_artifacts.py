import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from fraud_platform.artifacts import (
    ArtifactMetadata,
    calculate_sha256,
    load_artifact_metadata,
    validate_artifact_integrity,
)


def build_metadata_dict(
    **overrides: Any,
) -> dict[str, Any]:
    metadata: dict[str, Any] = {
        "model_version": "test-v1",
        "model_file": "model.pkl",
        "columns_file": "columns.pkl",
        "threshold_file": "threshold.pkl",
        "model_sha256": "a" * 64,
        "columns_sha256": "b" * 64,
        "threshold_sha256": "c" * 64,
    }
    metadata.update(overrides)

    return metadata


def test_calculate_sha256_is_stable(
    tmp_path: Path,
) -> None:
    file_path = tmp_path / "example.bin"
    file_path.write_bytes(b"fraud-platform")

    first = calculate_sha256(file_path)
    second = calculate_sha256(file_path)

    assert first == second
    assert len(first) == 64


def test_calculate_sha256_matches_hashlib(
    tmp_path: Path,
) -> None:
    content = b"trusted-model-artifact"
    file_path = tmp_path / "example.bin"
    file_path.write_bytes(content)

    checksum = calculate_sha256(file_path)

    assert checksum == hashlib.sha256(content).hexdigest()


def test_calculate_sha256_reads_multiple_chunks(
    tmp_path: Path,
) -> None:
    content = b"abcdefghij"
    file_path = tmp_path / "large.bin"
    file_path.write_bytes(content)

    checksum = calculate_sha256(
        file_path,
        chunk_size=3,
    )

    assert checksum == hashlib.sha256(content).hexdigest()


def test_calculate_sha256_accepts_string_path(
    tmp_path: Path,
) -> None:
    file_path = tmp_path / "example.bin"
    file_path.write_bytes(b"fraud-platform")

    checksum = calculate_sha256(str(file_path))

    assert len(checksum) == 64


def test_calculate_sha256_rejects_missing_file(
    tmp_path: Path,
) -> None:
    missing_path = tmp_path / "missing.bin"

    with pytest.raises(
        FileNotFoundError,
        match="file does not exist",
    ):
        calculate_sha256(missing_path)


def test_load_valid_metadata(
    tmp_path: Path,
) -> None:
    metadata_path = tmp_path / "metadata.json"

    metadata_path.write_text(
        json.dumps(build_metadata_dict()),
        encoding="utf-8",
    )

    metadata = load_artifact_metadata(metadata_path)

    assert metadata.model_version == "test-v1"
    assert metadata.model_file == "model.pkl"
    assert metadata.columns_file == "columns.pkl"
    assert metadata.threshold_file == "threshold.pkl"
    assert metadata.model_sha256 == "a" * 64
    assert metadata.columns_sha256 == "b" * 64
    assert metadata.threshold_sha256 == "c" * 64


def test_load_metadata_accepts_string_path(
    tmp_path: Path,
) -> None:
    metadata_path = tmp_path / "metadata.json"
    metadata_path.write_text(
        json.dumps(build_metadata_dict()),
        encoding="utf-8",
    )

    metadata = load_artifact_metadata(str(metadata_path))

    assert metadata.model_version == "test-v1"


def test_metadata_values_are_converted_to_strings() -> None:
    metadata = ArtifactMetadata.from_dict(
        build_metadata_dict(
            model_version=123,
            model_file=456,
            columns_file=789,
            threshold_file=101,
            model_sha256=111,
            columns_sha256=222,
            threshold_sha256=333,
        )
    )

    assert metadata.model_version == "123"
    assert metadata.model_file == "456"
    assert metadata.columns_file == "789"
    assert metadata.threshold_file == "101"
    assert metadata.model_sha256 == "111"
    assert metadata.columns_sha256 == "222"
    assert metadata.threshold_sha256 == "333"


def test_missing_metadata_field_is_rejected() -> None:
    metadata = build_metadata_dict()
    metadata.pop("model_file")

    with pytest.raises(
        ValueError,
        match="missing required fields",
    ):
        ArtifactMetadata.from_dict(metadata)


def test_multiple_missing_metadata_fields_are_reported() -> None:
    metadata = build_metadata_dict()
    metadata.pop("model_file")
    metadata.pop("threshold_sha256")

    with pytest.raises(ValueError) as error:
        ArtifactMetadata.from_dict(metadata)

    message = str(error.value)

    assert "model_file" in message
    assert "threshold_sha256" in message


def test_missing_metadata_file_is_rejected(
    tmp_path: Path,
) -> None:
    metadata_path = tmp_path / "missing-metadata.json"

    with pytest.raises(
        FileNotFoundError,
        match="metadata file is missing",
    ):
        load_artifact_metadata(metadata_path)


def test_invalid_metadata_json_is_rejected(
    tmp_path: Path,
) -> None:
    metadata_path = tmp_path / "metadata.json"
    metadata_path.write_text(
        "{invalid json",
        encoding="utf-8",
    )

    with pytest.raises(
        ValueError,
        match="invalid JSON",
    ):
        load_artifact_metadata(metadata_path)


@pytest.mark.parametrize(
    "raw_metadata",
    [
        [],
        ["model"],
        "metadata",
        123,
        None,
    ],
)
def test_metadata_must_be_json_object(
    tmp_path: Path,
    raw_metadata: Any,
) -> None:
    metadata_path = tmp_path / "metadata.json"
    metadata_path.write_text(
        json.dumps(raw_metadata),
        encoding="utf-8",
    )

    with pytest.raises(
        ValueError,
        match="JSON object",
    ):
        load_artifact_metadata(metadata_path)


def test_loaded_metadata_with_missing_fields_is_rejected(
    tmp_path: Path,
) -> None:
    metadata_path = tmp_path / "metadata.json"
    metadata_path.write_text(
        json.dumps(
            {
                "model_version": "test-v1",
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(
        ValueError,
        match="missing required fields",
    ):
        load_artifact_metadata(metadata_path)


def test_valid_artifact_integrity(
    tmp_path: Path,
) -> None:
    model_path = tmp_path / "model.pkl"
    columns_path = tmp_path / "columns.pkl"
    threshold_path = tmp_path / "threshold.pkl"

    model_path.write_bytes(b"model")
    columns_path.write_bytes(b"columns")
    threshold_path.write_bytes(b"threshold")

    metadata = ArtifactMetadata(
        model_version="test-v1",
        model_file=model_path.name,
        columns_file=columns_path.name,
        threshold_file=threshold_path.name,
        model_sha256=calculate_sha256(model_path),
        columns_sha256=calculate_sha256(columns_path),
        threshold_sha256=calculate_sha256(threshold_path),
    )

    validate_artifact_integrity(
        metadata,
        tmp_path,
    )


def test_artifact_integrity_accepts_string_directory(
    tmp_path: Path,
) -> None:
    model_path = tmp_path / "model.pkl"
    columns_path = tmp_path / "columns.pkl"
    threshold_path = tmp_path / "threshold.pkl"

    model_path.write_bytes(b"model")
    columns_path.write_bytes(b"columns")
    threshold_path.write_bytes(b"threshold")

    metadata = ArtifactMetadata(
        model_version="test-v1",
        model_file=model_path.name,
        columns_file=columns_path.name,
        threshold_file=threshold_path.name,
        model_sha256=calculate_sha256(model_path),
        columns_sha256=calculate_sha256(columns_path),
        threshold_sha256=calculate_sha256(threshold_path),
    )

    validate_artifact_integrity(
        metadata,
        str(tmp_path),
    )


def test_uppercase_checksum_is_accepted(
    tmp_path: Path,
) -> None:
    model_path = tmp_path / "model.pkl"
    columns_path = tmp_path / "columns.pkl"
    threshold_path = tmp_path / "threshold.pkl"

    model_path.write_bytes(b"model")
    columns_path.write_bytes(b"columns")
    threshold_path.write_bytes(b"threshold")

    metadata = ArtifactMetadata(
        model_version="test-v1",
        model_file=model_path.name,
        columns_file=columns_path.name,
        threshold_file=threshold_path.name,
        model_sha256=calculate_sha256(model_path).upper(),
        columns_sha256=calculate_sha256(columns_path).upper(),
        threshold_sha256=calculate_sha256(threshold_path).upper(),
    )

    validate_artifact_integrity(
        metadata,
        tmp_path,
    )


def test_checksum_mismatch_is_rejected(
    tmp_path: Path,
) -> None:
    model_path = tmp_path / "model.pkl"
    columns_path = tmp_path / "columns.pkl"
    threshold_path = tmp_path / "threshold.pkl"

    model_path.write_bytes(b"model")
    columns_path.write_bytes(b"columns")
    threshold_path.write_bytes(b"threshold")

    metadata = ArtifactMetadata(
        model_version="test-v1",
        model_file=model_path.name,
        columns_file=columns_path.name,
        threshold_file=threshold_path.name,
        model_sha256="0" * 64,
        columns_sha256=calculate_sha256(columns_path),
        threshold_sha256=calculate_sha256(threshold_path),
    )

    with pytest.raises(
        ValueError,
        match="Checksum mismatch",
    ):
        validate_artifact_integrity(
            metadata,
            tmp_path,
        )


def test_missing_artifact_is_rejected(
    tmp_path: Path,
) -> None:
    columns_path = tmp_path / "columns.pkl"
    threshold_path = tmp_path / "threshold.pkl"

    columns_path.write_bytes(b"columns")
    threshold_path.write_bytes(b"threshold")

    metadata = ArtifactMetadata(
        model_version="test-v1",
        model_file="missing-model.pkl",
        columns_file=columns_path.name,
        threshold_file=threshold_path.name,
        model_sha256="0" * 64,
        columns_sha256=calculate_sha256(columns_path),
        threshold_sha256=calculate_sha256(threshold_path),
    )

    with pytest.raises(
        ValueError,
        match="Missing artefact: missing-model.pkl",
    ):
        validate_artifact_integrity(
            metadata,
            tmp_path,
        )


def test_multiple_integrity_failures_are_reported(
    tmp_path: Path,
) -> None:
    model_path = tmp_path / "model.pkl"
    threshold_path = tmp_path / "threshold.pkl"

    model_path.write_bytes(b"model")
    threshold_path.write_bytes(b"threshold")

    metadata = ArtifactMetadata(
        model_version="test-v1",
        model_file=model_path.name,
        columns_file="missing-columns.pkl",
        threshold_file=threshold_path.name,
        model_sha256="0" * 64,
        columns_sha256="1" * 64,
        threshold_sha256="2" * 64,
    )

    with pytest.raises(ValueError) as error:
        validate_artifact_integrity(
            metadata,
            tmp_path,
        )

    message = str(error.value)

    assert "Checksum mismatch: model.pkl" in message
    assert "Missing artefact: missing-columns.pkl" in message
    assert "Checksum mismatch: threshold.pkl" in message
