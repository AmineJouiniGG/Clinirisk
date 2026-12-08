import os
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _load_config(environment, extra_environment=None):
    env = os.environ.copy()
    env.pop("SECRET_KEY", None)
    env.pop("DATABASE_URL", None)
    env["ENVIRONMENT"] = environment
    if extra_environment:
        env.update(extra_environment)
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "from backend.app.config import settings; "
                "print(settings.ENVIRONMENT); "
                "print(bool(settings.SECRET_KEY)); "
                "print(settings.DATABASE_URL)"
            ),
        ],
        cwd=PROJECT_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    return result


def test_production_config_requires_secret_key():
    result = _load_config("production")

    assert result.returncode != 0
    assert "Missing required production configuration" in result.stderr
    assert "SECRET_KEY" in result.stderr


def test_production_config_requires_postgresql_database_credentials():
    result = _load_config(
        "production",
        {
            "SECRET_KEY": "x" * 32,
            "DATABASE_URL": "sqlite:///./clinirisk.db",
        },
    )

    assert result.returncode != 0
    assert "DATABASE_URL must use PostgreSQL" in result.stderr


def test_valid_production_config_loads():
    result = _load_config(
        "production",
        {
            "SECRET_KEY": "x" * 32,
            "DATABASE_URL": "postgresql://clinirisk_user:local-only@localhost/clinirisk",
        },
    )

    assert result.returncode == 0
    assert "production" in result.stdout


def test_development_config_uses_ephemeral_secret_and_sqlite():
    result = _load_config("development")

    assert result.returncode == 0
    assert "development" in result.stdout
    assert "sqlite:///./clinirisk.db" in result.stdout


def test_env_files_are_gitignored_but_example_is_not():
    ignored = subprocess.run(
        ["git", "check-ignore", "-q", ".env"],
        cwd=PROJECT_ROOT,
        check=False,
    )
    ignored_local = subprocess.run(
        ["git", "check-ignore", "-q", ".env.local"],
        cwd=PROJECT_ROOT,
        check=False,
    )
    example_ignored = subprocess.run(
        ["git", "check-ignore", "-q", ".env.example"],
        cwd=PROJECT_ROOT,
        check=False,
    )

    assert ignored.returncode == 0
    assert ignored_local.returncode == 0
    assert example_ignored.returncode != 0


def test_compose_has_no_hardcoded_secret_fallbacks():
    compose = (PROJECT_ROOT / "docker-compose.yml").read_text(encoding="utf-8")

    assert "CliniriskSecureDb" not in compose
    assert "clinirisk-super-secret-key" not in compose
    assert "${POSTGRES_PASSWORD:?POSTGRES_PASSWORD is required}" in compose
    assert "${SECRET_KEY:?SECRET_KEY is required}" in compose


def test_demo_admin_seeding_is_development_gated():
    main_source = (
        PROJECT_ROOT / "backend" / "app" / "main.py"
    ).read_text(encoding="utf-8")

    assert "settings.ENVIRONMENT not in" in main_source
    assert "DEMO_ADMIN_USERNAME" in main_source
    assert "DEMO_ADMIN_PASSWORD" in main_source
