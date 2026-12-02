"""Keeps the documentation honest: links resolve, the API/config/scripts it mentions really exist."""

import re
from pathlib import Path

import pytest

from app.main import create_app
from app.core.config import Settings

ROOT = Path(__file__).resolve().parent.parent
MARKDOWN = [ROOT / "README.md", ROOT / "evaluation" / "README.md", *sorted((ROOT / "docs").glob("*.md"))]
README = (ROOT / "README.md").read_text()
ALL_DOCS = "\n".join(p.read_text() for p in MARKDOWN)


def links(path: Path) -> list[str]:
    text = re.sub(r"```.*?```", "", path.read_text(), flags=re.S)  # ignore code blocks
    return [m for m in re.findall(r"\]\(([^)\s]+)\)", text) if not m.startswith(("http://", "https://", "mailto:", "#"))]


@pytest.mark.parametrize("doc", MARKDOWN, ids=lambda p: str(p.relative_to(ROOT)))
def test_relative_links_resolve(doc):
    for link in links(doc):
        target = (doc.parent / link.split("#")[0]).resolve()
        assert target.exists(), f"{doc.relative_to(ROOT)}: broken link {link!r}"


@pytest.mark.parametrize("doc", MARKDOWN, ids=lambda p: str(p.relative_to(ROOT)))
def test_code_fences_are_balanced(doc):
    assert doc.read_text().count("```") % 2 == 0


def test_readme_lists_every_real_api_route():
    app = create_app(Settings(embedding_provider="hashing", warmup_embedder=False, log_level="CRITICAL"))
    for path, operations in app.openapi()["paths"].items():
        short = re.sub(r"\{\w+\}", "{}", path.removeprefix("/api/v1"))
        readme = re.sub(r"\{\w+\}", "{}", README)  # the README writes {id}; OpenAPI says {document_id}
        for method in operations:
            assert f"| {method.upper()} | `{short}" in readme, f"README is missing {method.upper()} {short}"


def test_every_env_example_variable_is_documented_somewhere():
    names = re.findall(r"^([A-Z][A-Z0-9_]+)=", (ROOT / ".env.example").read_text(), re.M)
    undocumented = [n for n in names if n not in ALL_DOCS]
    assert undocumented == [], f"variables in .env.example never mentioned in the docs: {undocumented}"


def test_env_example_variables_are_real_settings_or_compose_inputs():
    settings_fields = {f.upper() for f in Settings.model_fields}
    compose_only = {"POSTGRES_USER", "POSTGRES_PASSWORD", "POSTGRES_DB", "FRONTEND_PORT", "BACKEND_PORT"}
    for name in re.findall(r"^([A-Z][A-Z0-9_]+)=", (ROOT / ".env.example").read_text(), re.M):
        assert name in settings_fields | compose_only, f"{name} in .env.example is not a Settings field"


def test_every_setting_is_listed_in_env_example_so_nothing_is_undocumented():
    listed = set(re.findall(r"^([A-Z][A-Z0-9_]+)=", (ROOT / ".env.example").read_text(), re.M))
    missing = {f.upper() for f in Settings.model_fields} - listed - {"APP_VERSION"}
    assert missing == set(), f"settings missing from .env.example: {sorted(missing)}"


def test_configuration_reference_matches_the_code_defaults():
    deployment = (ROOT / "docs" / "deployment.md").read_text()
    deployment = deployment[deployment.index("### Complete reference"):]  # the short table above it shows *compose* defaults
    for name, field in Settings.model_fields.items():
        assert f"`{name.upper()}`" in deployment, f"{name.upper()} missing from the configuration reference"
        if isinstance(field.default, (int, float, str)) and not isinstance(field.default, bool) and field.default != "" and name not in {"database_url", "upload_dir"}:
            row = next(line for line in deployment.splitlines() if line.startswith(f"| `{name.upper()}`"))
            assert f"`{field.default}`" in row, f"{name.upper()}: documented default differs from the code ({field.default!r})"


def test_scripts_and_modules_mentioned_in_the_docs_exist():
    for script in set(re.findall(r"\b((?:evaluation/)?scripts/[A-Za-z_]+\.py)", ALL_DOCS)):
        assert (ROOT / script).is_file() or (ROOT / "evaluation" / script).is_file(), f"docs mention {script}, which does not exist"
    for module in set(re.findall(r"python -m ([a-z_.]+)", ALL_DOCS)) - {"venv", "pip"}:  # stdlib modules are not ours
        base = "backend" if module.startswith("app.") else "."
        assert (ROOT / base / module.replace(".", "/")).with_suffix(".py").is_file() or (ROOT / base / module.replace(".", "/")).is_dir(), f"docs mention `python -m {module}`"


def test_readme_covers_every_section_the_spec_requires():
    required = ["Problem statement", "Objective", "Key features", "Architecture", "Technology stack", "Agent workflow", "RAG workflow", "MCP architecture",
                "Database design", "API endpoints", "Installation", "Environment variables", "Docker setup", "Running locally", "Example queries",
                "Evaluation methodology", "Results", "Screenshots", "Future improvements"]
    headings = re.findall(r"^## (?:\d+\. )?(.+)$", README, re.M)
    for title in required:
        assert any(h.startswith(title) for h in headings), f"README is missing a '{title}' section"


def test_interview_notes_cover_every_required_topic():
    notes = (ROOT / "docs" / "interview_prep.md").read_text().lower()
    for topic in ["why rag", "why langgraph", "why mcp", "why fastapi", "pgvector", "docker", "sentence transformers", "select tools", "retrieval work",
                  "hallucinations", "evaluated", "limitations", "future improvements"]:
        assert topic in notes, f"interview_prep.md is missing: {topic}"


def test_readme_does_not_claim_unmeasured_agent_results():
    """No accuracy/latency figures for the agent may appear in the docs while no real-LLM evaluation has been run."""
    results = list((ROOT / "evaluation" / "results").glob("agent_*.json"))
    if not results:
        assert "Agent evaluation: not run" in README and "No agent-evaluation results are included" in (ROOT / "evaluation" / "README.md").read_text()


def test_committed_results_are_labelled_and_match_the_dataset():
    import hashlib
    import json
    results = ROOT / "evaluation" / "results" / "retrieval_hashing-test-embedder.json"
    assert hashlib.sha256((ROOT / "evaluation" / "datasets" / "qa.jsonl").read_bytes()).hexdigest() == json.loads(results.read_text())["run"]["dataset_sha256"]
    assert "NOT representative" in results.with_suffix(".md").read_text()


def test_no_secrets_or_env_files_in_the_repository():
    assert not (ROOT / ".env").exists()
    pattern = re.compile(r"\b(xai|sk|gsk)[_-][A-Za-z0-9_-]{32,}")  # real keys are 40+ chars; test fixtures use short fake ones
    for path in ROOT.rglob("*"):
        if path.is_file() and not any(part in {"node_modules", ".git", "dist", "__pycache__", ".pytest_cache"} for part in path.parts) \
                and path.suffix in {".py", ".md", ".yml", ".yaml", ".ts", ".tsx", ".json", ".example", ".sh", ".conf", ".toml", ".cfg", ".ini", ".txt", ""}:
            try:
                assert not pattern.search(path.read_text(errors="ignore")), f"possible API key in {path.relative_to(ROOT)}"
            except (UnicodeDecodeError, IsADirectoryError):
                continue
