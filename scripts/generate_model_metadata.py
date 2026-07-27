"""Generate integrity metadata for trusted model artefacts."""

import json
from pathlib import Path

from fraud_platform.artifacts import calculate_sha256

BASE_DIR = Path(__file__).resolve().parents[1]
MODELS_DIR = BASE_DIR / "models"

MODEL_FILE = "fraud_model.pkl"
COLUMNS_FILE = "model_columns.pkl"
THRESHOLD_FILE = "best_threshold.pkl"
METADATA_FILE = MODELS_DIR / "metadata.json"


def main() -> None:
    """Generate metadata.json for the current trusted artefacts."""

    required_files = [
        MODEL_FILE,
        COLUMNS_FILE,
        THRESHOLD_FILE,
    ]

    missing_files = [
        filename for filename in required_files if not (MODELS_DIR / filename).is_file()
    ]

    if missing_files:
        raise FileNotFoundError(
            "Cannot generate metadata because artefacts are missing: "
            + ", ".join(missing_files)
        )

    metadata = {
        "model_version": "legacy-random-forest-v1",
        "model_file": MODEL_FILE,
        "columns_file": COLUMNS_FILE,
        "threshold_file": THRESHOLD_FILE,
        "model_sha256": calculate_sha256(MODELS_DIR / MODEL_FILE),
        "columns_sha256": calculate_sha256(MODELS_DIR / COLUMNS_FILE),
        "threshold_sha256": calculate_sha256(MODELS_DIR / THRESHOLD_FILE),
    }

    with METADATA_FILE.open(
        "w",
        encoding="utf-8",
    ) as metadata_file:
        json.dump(
            metadata,
            metadata_file,
            indent=2,
        )

        metadata_file.write("\n")

    print(f"Generated metadata: {METADATA_FILE}")


if __name__ == "__main__":
    main()
