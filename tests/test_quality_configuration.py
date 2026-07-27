from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
PYPROJECT_PATH = REPOSITORY_ROOT / "pyproject.toml"


def read_pyproject() -> str:
    return PYPROJECT_PATH.read_text(encoding="utf-8")


def test_pyproject_exists() -> None:
    assert PYPROJECT_PATH.is_file()


def test_ruff_is_a_development_dependency() -> None:
    pyproject = read_pyproject()

    assert '"ruff"' in pyproject


def test_mypy_is_a_development_dependency() -> None:
    pyproject = read_pyproject()

    assert '"mypy"' in pyproject


def test_pandas_stubs_are_a_development_dependency() -> None:
    pyproject = read_pyproject()

    assert '"pandas-stubs"' in pyproject


def test_bandit_is_a_development_dependency() -> None:
    pyproject = read_pyproject()

    assert '"bandit[toml]"' in pyproject


def test_pip_audit_is_a_development_dependency() -> None:
    pyproject = read_pyproject()

    assert '"pip-audit"' in pyproject


def test_ruff_targets_python_312() -> None:
    pyproject = read_pyproject()

    assert 'target-version = "py312"' in pyproject


def test_ruff_uses_expected_line_length() -> None:
    pyproject = read_pyproject()

    assert "line-length = 88" in pyproject


def test_ruff_linting_is_configured() -> None:
    pyproject = read_pyproject()

    assert "[tool.ruff.lint]" in pyproject
    assert '"E"' in pyproject
    assert '"F"' in pyproject
    assert '"I"' in pyproject
    assert '"B"' in pyproject
    assert '"UP"' in pyproject


def test_ruff_formatting_is_configured() -> None:
    pyproject = read_pyproject()

    assert "[tool.ruff.format]" in pyproject
    assert 'quote-style = "double"' in pyproject


def test_mypy_targets_python_312() -> None:
    pyproject = read_pyproject()

    assert "[tool.mypy]" in pyproject
    assert 'python_version = "3.12"' in pyproject


def test_mypy_checks_core_package() -> None:
    pyproject = read_pyproject()

    assert '"fraud_platform"' in pyproject
    assert '"scripts"' in pyproject


def test_mypy_requires_function_annotations() -> None:
    pyproject = read_pyproject()

    assert "disallow_untyped_defs = true" in pyproject


def test_mypy_reports_error_codes() -> None:
    pyproject = read_pyproject()

    assert "show_error_codes = true" in pyproject


def test_bandit_configuration_exists() -> None:
    pyproject = read_pyproject()

    assert "[tool.bandit]" in pyproject


def test_bandit_excludes_tests() -> None:
    pyproject = read_pyproject()

    assert '"tests"' in pyproject


def test_bandit_excludes_notebooks() -> None:
    pyproject = read_pyproject()

    assert '"notebooks"' in pyproject
