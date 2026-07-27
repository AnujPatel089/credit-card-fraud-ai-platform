from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
WORKFLOW_PATH = REPOSITORY_ROOT / ".github" / "workflows" / "ci.yml"


def read_workflow() -> str:
    return WORKFLOW_PATH.read_text(encoding="utf-8")


def test_ci_workflow_exists() -> None:
    assert WORKFLOW_PATH.is_file()


def test_ci_workflow_uses_python_312() -> None:
    workflow = read_workflow()

    assert 'python-version: "3.12"' in workflow


def test_ci_installs_development_dependencies() -> None:
    workflow = read_workflow()

    assert 'python -m pip install -e ".[dev]"' in workflow


def test_ci_runs_ruff_lint_checks() -> None:
    workflow = read_workflow()

    assert "python -m ruff check ." in workflow


def test_ci_checks_ruff_formatting() -> None:
    workflow = read_workflow()

    assert "python -m ruff format --check ." in workflow


def test_ci_runs_mypy() -> None:
    workflow = read_workflow()

    assert "python -m mypy" in workflow


def test_ci_runs_bandit_security_scan() -> None:
    workflow = read_workflow()

    assert "python -m bandit" in workflow
    assert "-c pyproject.toml" in workflow
    assert "-r fraud_platform app scripts" in workflow


def test_ci_runs_dependency_audit() -> None:
    workflow = read_workflow()

    assert "python -m pip_audit ." in workflow


def test_ci_runs_coverage() -> None:
    workflow = read_workflow()

    assert "--cov=fraud_platform" in workflow
    assert "--cov-report=term-missing" in workflow
    assert "--cov-report=xml" in workflow


def test_ci_builds_docker_image() -> None:
    workflow = read_workflow()

    assert "docker build" in workflow
    assert "credit-card-fraud-ai-platform:ci" in workflow


def test_ci_uploads_coverage_artifact() -> None:
    workflow = read_workflow()

    assert "actions/upload-artifact@v4" in workflow
    assert "coverage-report" in workflow
    assert "coverage.xml" in workflow
    assert "if-no-files-found: error" in workflow


def test_ci_uses_read_only_repository_permissions() -> None:
    workflow = read_workflow()

    assert "permissions:" in workflow
    assert "contents: read" in workflow


def test_ci_has_timeout() -> None:
    workflow = read_workflow()

    assert "timeout-minutes: 20" in workflow
