import importlib
from pathlib import Path

import fraud_platform


def test_package_can_be_imported() -> None:
    imported_package = importlib.import_module("fraud_platform")

    assert imported_package is fraud_platform


def test_package_path_exists() -> None:
    package_file = Path(fraud_platform.__file__)

    assert package_file.is_file()
    assert package_file.parent.name == ("fraud_platform")


def test_core_modules_can_be_imported() -> None:
    module_names = [
        "fraud_platform.artifacts",
        "fraud_platform.config",
        "fraud_platform.features",
        "fraud_platform.health",
        "fraud_platform.inference",
        "fraud_platform.logging_config",
        "fraud_platform.risk",
        "fraud_platform.schemas",
        "fraud_platform.settings",
    ]

    for module_name in module_names:
        imported_module = importlib.import_module(module_name)

        assert imported_module is not None
