import importlib
import os
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[2]
BACKEND = ROOT / "backend"


def _read_assignments(path: Path) -> dict[str, str]:
    assignments = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        key, separator, value = stripped.partition("=")
        if separator:
            assignments[key] = value
    return assignments


def test_readme_is_utf8_and_documents_target_architecture() -> None:
    readme = (ROOT / "README.md").read_bytes()

    assert not readme.startswith((b"\xff\xfe", b"\xfe\xff", b"\xef\xbb\xbf"))
    content = readme.decode("utf-8")
    assert len(content.strip()) > 100
    for term in ("FastAPI", "Pydantic Settings", "Neon PostgreSQL", "FFmpeg", "Pillow"):
        assert term in content
    assert "Phase 1 - Repository foundation: complete." in content
    assert "Phase 2 - Backend foundation: complete." in content
    assert "Phase 3 - Provider and billing safety: implemented." in content
    assert "Phases 4-7 - Not implemented." in content
    assert "`openrouter/free` router alias is rejected" in content
    assert "Only Phase 1 is in scope now" not in content


def test_env_example_keeps_billing_defaults_fail_closed() -> None:
    env_path = ROOT / ".env.example"
    content = env_path.read_text(encoding="utf-8")
    assignments = _read_assignments(env_path)

    assert not any(key.endswith("_BILLING_CLASSIFICATION") for key in assignments)
    assert "OPENROUTER_ENFORCE_FREE_ONLY" not in assignments
    assert "OPENROUTER_ENFORCE_FREE_ONLY" not in content

    expected_values = {
        "ALLOW_PAID_APIS": "false",
        "ALLOW_PAID_FALLBACK": "false",
        "MAX_DAILY_USD": "0.00",
        "MAX_MONTHLY_USD": "0.00",
        "MAX_ESTIMATED_USD_PER_PROJECT": "0.00",
        "MAX_TOKENS_PER_PROJECT": "120000",
        "DEFAULT_LLM_PROVIDER": "openrouter",
        "OPENROUTER_ENABLED": "true",
        "OPENROUTER_MODEL": "",
        "DEEPSEEK_MODEL": "",
        "GROQ_MODEL": "",
        "ANTHROPIC_MODEL": "",
        "GEMINI_MODEL": "",
    }
    for key, value in expected_values.items():
        assert assignments.get(key) == value
    assert "concrete model ID after its provider endpoints are verified." in content

    disabled_flags = (
        "DEEPSEEK_ENABLED",
        "GROQ_ENABLED",
        "ANTHROPIC_ENABLED",
        "GEMINI_ENABLED",
        "AUX_WEB_SEARCH_ENABLED",
        "AUX_EXTERNAL_FILE_PARSING_ENABLED",
        "AUX_PAID_TOOLS_ENABLED",
        "AUX_METERED_INTEGRATIONS_ENABLED",
        "AI_IMAGE_GEN_ENABLED",
        "AI_VIDEO_GEN_ENABLED",
    )
    for key in disabled_flags:
        assert assignments.get(key) == "false"


def test_gitignore_protects_local_and_generated_files() -> None:
    rules = {
        line.strip()
        for line in (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
        if line.strip()
    }

    required_rules = {
        ".env",
        ".env.*",
        "!.env.example",
        ".venv/",
        "backend/.venv/",
        "__pycache__/",
        "*.py[cod]",
        ".pytest_cache/",
        "frontend/node_modules/",
        "frontend/dist/",
        "data/",
        "output/",
        ".vscode/",
        "Thumbs.db",
        ".DS_Store",
    }
    assert required_rules <= rules
    assert "*.png" not in rules
    assert "*.jpg" not in rules
    assert "!docs/*.png" not in rules


@pytest.mark.parametrize(
    "module_name",
    (
        "fastapi",
        "uvicorn",
        "pydantic",
        "pydantic_settings",
        "dotenv",
        "sqlalchemy",
        "psycopg",
        "alembic",
        "httpx",
        "PIL",
        "pytest",
        "pytest_asyncio",
        "respx",
    ),
)
def test_phase1_dependencies_import(module_name: str) -> None:
    importlib.import_module(module_name)


def test_backend_has_no_unapproved_or_misnamed_files() -> None:
    forbidden_names = {"mocks.py", "registry.py", "pytest.ini"}
    for root, directories, filenames in os.walk(BACKEND):
        directories[:] = [
            name for name in directories if name not in {".venv", "__pycache__"}
        ]
        assert forbidden_names.isdisjoint(filenames), root
