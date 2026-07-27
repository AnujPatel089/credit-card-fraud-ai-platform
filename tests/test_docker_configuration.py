from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]

DOCKERFILE_PATH = REPOSITORY_ROOT / "Dockerfile"

DOCKERIGNORE_PATH = REPOSITORY_ROOT / ".dockerignore"


def read_dockerfile() -> str:
    return DOCKERFILE_PATH.read_text(encoding="utf-8")


def read_dockerignore() -> str:
    return DOCKERIGNORE_PATH.read_text(encoding="utf-8")


def test_dockerfile_exists() -> None:
    assert DOCKERFILE_PATH.is_file()


def test_dockerignore_exists() -> None:
    assert DOCKERIGNORE_PATH.is_file()


def test_docker_uses_python_312_slim() -> None:
    dockerfile = read_dockerfile()

    assert "FROM python:3.12-slim" in dockerfile


def test_docker_runs_as_non_root_user() -> None:
    dockerfile = read_dockerfile()

    assert "USER appuser" in dockerfile
    assert "useradd" in dockerfile


def test_docker_exposes_streamlit_port() -> None:
    dockerfile = read_dockerfile()

    assert "EXPOSE 8501" in dockerfile


def test_docker_has_healthcheck() -> None:
    dockerfile = read_dockerfile()

    assert "HEALTHCHECK" in dockerfile
    assert "/_stcore/health" in dockerfile


def test_docker_runs_streamlit_as_module() -> None:
    dockerfile = read_dockerfile()

    assert '"streamlit"' in dockerfile
    assert '"app/streamlit_app.py"' in dockerfile


def test_docker_installs_project_from_pyproject() -> None:
    dockerfile = read_dockerfile()

    assert "COPY pyproject.toml README.md ./" in dockerfile
    assert "python -m pip install ." in dockerfile


def test_docker_disables_streamlit_telemetry() -> None:
    dockerfile = read_dockerfile()

    assert "STREAMLIT_BROWSER_GATHER_USAGE_STATS=false" in dockerfile


def test_dockerignore_excludes_local_env() -> None:
    dockerignore = read_dockerignore()

    assert ".env" in dockerignore


def test_dockerignore_excludes_git_directory() -> None:
    dockerignore = read_dockerignore()

    assert ".git" in dockerignore


def test_dockerignore_excludes_test_cache() -> None:
    dockerignore = read_dockerignore()

    assert ".pytest_cache" in dockerignore
    assert "__pycache__" in dockerignore
