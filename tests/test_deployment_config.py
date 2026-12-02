"""Static checks of the Docker artifacts. These do NOT replace `docker compose up`: they catch the mistakes that otherwise only
surface at build time (missing COPY sources, typos in env var names, values the app rejects) and pin the isolation properties."""

import fnmatch
import os
import re
import shlex
import subprocess
import sys
import time
from pathlib import Path

import pytest
import yaml
from sqlalchemy import create_engine, text
from sqlalchemy.engine import make_url

from app.core.config import Settings
from tests.conftest import TEST_DATABASE_URL

ROOT = Path(__file__).resolve().parent.parent
COMPOSE = yaml.safe_load((ROOT / "docker-compose.yml").read_text())
SERVICES = COMPOSE["services"]
VAR = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::([-?])([^}]*))?\}")
SENSITIVE = re.compile(r"(PASSWORD|API_KEY|TOKEN|SECRET)", re.I)
DOCKERFILES = {"backend": ("backend", "backend/Dockerfile"), "mcp-server": (".", "mcp_server/Dockerfile"), "frontend": ("frontend", "frontend/Dockerfile")}


def env_of(service: str) -> dict[str, str]:
    env = SERVICES[service].get("environment", {})
    return {k: str(v) for k, v in env.items()} if isinstance(env, dict) else dict(item.split("=", 1) for item in env)


def resolve(value: str, overrides: dict[str, str] | None = None) -> str:
    """Resolve ${VAR:-default} the way compose does (with POSTGRES_PASSWORD supplied)."""
    values = {"POSTGRES_PASSWORD": "test-password", **(overrides or {})}
    return VAR.sub(lambda m: values.get(m.group(1), m.group(3) if m.group(2) == "-" else ""), value)


def dockerfile_lines(path: Path) -> list[str]:
    logical, buffer = [], ""
    for raw in path.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        buffer += line.rstrip("\\").strip() + " "
        if not line.endswith("\\"):
            logical.append(buffer.strip())
            buffer = ""
    return logical


class TestComposeStructure:
    def test_expected_services_exist(self):
        assert set(SERVICES) == {"db", "mcp-server", "backend", "frontend"}

    def test_depends_on_targets_exist_and_use_valid_conditions(self):
        for name, svc in SERVICES.items():
            for dep, spec in svc.get("depends_on", {}).items():
                assert dep in SERVICES, f"{name} depends on unknown service {dep}"
                assert spec["condition"] in {"service_started", "service_healthy", "service_completed_successfully"}

    def test_services_that_others_wait_on_define_healthchecks(self):
        for svc in SERVICES.values():
            for dep, spec in svc.get("depends_on", {}).items():
                if spec["condition"] == "service_healthy":
                    assert "healthcheck" in SERVICES[dep], f"{dep} is awaited as healthy but has no healthcheck"
        assert all("healthcheck" in s for s in SERVICES.values())

    def test_startup_order_is_db_then_tools_then_api_then_ui(self):
        assert SERVICES["backend"]["depends_on"]["db"]["condition"] == "service_healthy"
        assert "mcp-server" in SERVICES["backend"]["depends_on"]
        assert SERVICES["frontend"]["depends_on"]["backend"]["condition"] == "service_healthy"
        assert SERVICES["mcp-server"]["depends_on"]["db"]["condition"] == "service_healthy"

    def test_state_is_persisted_in_named_volumes(self):
        assert set(COMPOSE["volumes"]) == {"pgdata", "uploads"}
        assert any(v.startswith("pgdata:/var/lib/postgresql/data") for v in SERVICES["db"]["volumes"])
        assert any(v.startswith("uploads:/data/uploads") for v in SERVICES["backend"]["volumes"])

    def test_every_build_context_and_dockerfile_exists(self):
        for name, (context, dockerfile) in DOCKERFILES.items():
            build = SERVICES[name]["build"]
            assert (ROOT / build["context"] / build.get("dockerfile", "Dockerfile")).is_file(), name
            assert (ROOT / context).is_dir() and (ROOT / dockerfile).is_file()


class TestIsolation:
    def test_database_and_tool_server_are_never_published_to_the_host(self):
        assert "ports" not in SERVICES["db"] and "ports" not in SERVICES["mcp-server"]

    def test_backend_port_is_bound_to_localhost_only_because_it_trusts_proxy_headers(self):
        for port in SERVICES["backend"]["ports"]:
            assert port.startswith("127.0.0.1:"), port
        assert env_of("backend")["TRUST_PROXY_HEADERS"].lower() == "true"

    def test_data_network_is_internal_and_holds_db_and_tool_server_only(self):
        assert COMPOSE["networks"]["data"]["internal"] is True and not COMPOSE["networks"]["edge"].get("internal")
        assert SERVICES["db"]["networks"] == ["data"] and SERVICES["mcp-server"]["networks"] == ["data"]
        assert set(SERVICES["backend"]["networks"]) == {"data", "edge"}, "the backend needs `edge` to reach the LLM provider"
        assert SERVICES["frontend"]["networks"] == ["edge"]

    @pytest.mark.parametrize("name", ["mcp-server", "backend", "frontend"])
    def test_app_containers_drop_privileges(self, name):
        assert SERVICES[name]["cap_drop"] == ["ALL"] and "no-new-privileges:true" in SERVICES[name]["security_opt"]

    def test_only_the_frontend_is_published_on_all_interfaces(self):
        assert [p for p in SERVICES["frontend"]["ports"]] == ["${FRONTEND_PORT:-8080}:8080"]


class TestSecretsAndConfiguration:
    def test_no_literal_secrets_in_compose(self):
        raw = (ROOT / "docker-compose.yml").read_text()
        assert not re.search(r"\b(xai|sk|gsk)[_-][A-Za-z0-9_-]{8,}", raw)
        for name in SERVICES:
            for key, value in env_of(name).items():
                if SENSITIVE.search(key):
                    assert VAR.fullmatch(value), f"{name}.{key} must come from the environment, not be hard-coded"

    def test_the_database_password_is_required_not_defaulted(self):
        assert "${POSTGRES_PASSWORD:?" in (ROOT / "docker-compose.yml").read_text()

    def test_every_variable_compose_reads_is_documented_in_env_example(self):
        documented = set(re.findall(r"^([A-Z_]+)=", (ROOT / ".env.example").read_text(), re.M))
        used = set(VAR.findall((ROOT / "docker-compose.yml").read_text()) and [m[0] for m in VAR.findall((ROOT / "docker-compose.yml").read_text())])
        assert used - documented == set(), f"undocumented variables: {used - documented}"

    @pytest.mark.parametrize("name", ["backend", "mcp-server"])
    def test_env_names_are_real_settings_fields_and_values_are_accepted(self, name):
        """A typo like EMBEDING_PROVIDER would be silently ignored by pydantic-settings, so check every name explicitly."""
        resolved = {k: resolve(v) for k, v in env_of(name).items() if not k.startswith("POSTGRES_")}
        unknown = [k for k in resolved if k.lower() not in Settings.model_fields]
        assert unknown == [], f"{name}: not Settings fields: {unknown}"
        settings = Settings(_env_file=None, **{k.lower(): v for k, v in resolved.items()})
        assert settings.mcp_server_port == 8001 or name == "backend"

    def test_the_container_configuration_is_production_safe_by_default(self):
        settings = Settings(_env_file=None, **{k.lower(): resolve(v) for k, v in env_of("backend").items()})
        assert settings.app_env == "production" and settings.embedding_provider == "sentence_transformers" and not settings.docs_enabled
        assert settings.mcp_transport == "streamable-http" and settings.mcp_server_url == "http://mcp-server:8001/mcp"
        assert make_url(settings.database_url).host == "db"

    def test_mcp_allow_list_covers_the_service_name_used_by_the_backend(self):
        hosts = resolve(env_of("mcp-server")["MCP_ALLOWED_HOSTS"]).split(",")
        assert "mcp-server:*" in hosts


class TestDockerfiles:
    @pytest.mark.parametrize("name", list(DOCKERFILES))
    def test_runs_as_non_root_with_a_healthcheck_and_pinned_base(self, name):
        _, dockerfile = DOCKERFILES[name]
        lines = dockerfile_lines(ROOT / dockerfile)
        bases = [l.split()[1] for l in lines if l.upper().startswith("FROM ")]
        assert all(":" in b and not b.endswith(":latest") for b in bases if b != "build"), f"unpinned base image in {bases}"
        assert any(l.upper().startswith("HEALTHCHECK") for l in lines)
        if name != "frontend":  # nginx-unprivileged is already non-root
            assert any(l.upper().startswith("USER ") and not re.match(r"USER\s+(root|0)\b", l, re.I) for l in lines)
        assert not any(re.match(r"ADD\s+https?://", l, re.I) for l in lines)

    @pytest.mark.parametrize("name", list(DOCKERFILES))
    def test_every_copy_source_exists_in_the_build_context_and_is_not_dockerignored(self, name):
        context, dockerfile = DOCKERFILES[name]
        ignore_file = ROOT / context / ".dockerignore"
        patterns = [l.strip() for l in ignore_file.read_text().splitlines() if l.strip() and not l.startswith(("#", "!"))] if ignore_file.exists() else []
        for line in dockerfile_lines(ROOT / dockerfile):
            if not line.upper().startswith("COPY ") or "--from=" in line:
                continue
            parts = [p for p in shlex.split(line)[1:] if not p.startswith("--")]
            for source in parts[:-1]:
                if source == ".":
                    continue
                assert (ROOT / context / source).exists(), f"{dockerfile}: COPY source {source!r} not found in context {context!r}"
                ignored = [p for p in patterns if fnmatch.fnmatch(source, p) or source == p.rstrip("/") or source.startswith(p.rstrip("/") + "/")]
                assert not ignored, f"{dockerfile}: COPY source {source!r} is excluded by .dockerignore ({ignored})"

    def test_healthcheck_ports_match_exposed_ports(self):
        for name, port in (("backend", "8000"), ("mcp-server", "8001"), ("frontend", "8080")):
            text_ = (ROOT / DOCKERFILES[name][1]).read_text()
            assert f"EXPOSE {port}" in text_ and port in text_.split("HEALTHCHECK")[1]

    def test_dockerignore_files_keep_secrets_and_dependencies_out_of_the_build_context(self):
        for path in (".dockerignore", "backend/.dockerignore", "frontend/.dockerignore"):
            content = (ROOT / path).read_text().splitlines()
            assert ".env" in content, path
        assert "node_modules" in (ROOT / "frontend/.dockerignore").read_text()

    def test_requirements_split_keeps_test_tooling_out_of_the_image(self):
        runtime = (ROOT / "backend/requirements.txt").read_text()
        assert "pytest" not in runtime and "reportlab" not in runtime
        assert "-r requirements.txt" in (ROOT / "backend/requirements-dev.txt").read_text()
        assert "requirements-dev.txt" in (ROOT / "backend/.dockerignore").read_text()

    def test_cpu_only_torch_is_installed_before_the_requirements(self):
        text_ = (ROOT / "backend/Dockerfile").read_text()
        assert text_.index("download.pytorch.org/whl/cpu") < text_.index("pip install -r requirements.txt")

    def test_model_is_baked_in_and_runtime_is_offline(self):
        text_ = (ROOT / "backend/Dockerfile").read_text()
        assert "SentenceTransformer(" in text_ and "HF_HUB_OFFLINE=1" in text_
        assert text_.index("SentenceTransformer(") < text_.index("HF_HUB_OFFLINE=1")  # download first, then go offline


# ---- the entrypoint script, run for real (natively, against the test PostgreSQL) -------------------------------------

BIN = str(Path(sys.executable).parent)


@pytest.fixture
def fresh_database():
    base = make_url(TEST_DATABASE_URL)
    name = f"{base.database}_entry"
    admin = create_engine(base.set(database="postgres"), isolation_level="AUTOCOMMIT")
    with admin.connect() as conn:
        conn.execute(text(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)'))
        conn.execute(text(f'CREATE DATABASE "{name}"'))
    url = base.set(database=name)
    yield url.render_as_string(hide_password=False)
    with admin.connect() as conn:
        conn.execute(text(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)'))
    admin.dispose()


def run_entrypoint(url: str, *command: str, **env) -> subprocess.CompletedProcess:
    full_env = {**os.environ, "DATABASE_URL": url, "PATH": f"{BIN}:{os.environ['PATH']}", "PYTHONPATH": str(ROOT / "backend"), **env}
    return subprocess.run(["sh", str(ROOT / "backend/docker-entrypoint.sh"), *command], capture_output=True, text=True, env=full_env, cwd=ROOT / "backend", timeout=60)


class TestEntrypoint:
    def test_waits_for_db_migrates_then_execs_the_command(self, fresh_database):
        done = run_entrypoint(fresh_database, "echo", "server-started")
        assert done.returncode == 0, done.stderr
        assert done.stdout.index("database is up") < done.stdout.index("applying migrations") < done.stdout.index("server-started")
        engine = create_engine(fresh_database)
        with engine.connect() as conn:
            assert conn.scalar(text("select version_num from alembic_version")) == "0002"
            assert conn.scalar(text("select count(*) from information_schema.tables where table_name in ('documents','document_chunks','query_history','tool_execution_logs')")) == 4
            assert conn.scalar(text("select extversion from pg_extension where extname='vector'"))
        engine.dispose()

    def test_is_idempotent_across_restarts(self, fresh_database):
        assert run_entrypoint(fresh_database, "true").returncode == 0
        again = run_entrypoint(fresh_database, "echo", "second-start")
        assert again.returncode == 0 and "second-start" in again.stdout

    def test_migrations_can_be_skipped(self, fresh_database):
        done = run_entrypoint(fresh_database, "true", RUN_MIGRATIONS="false")
        assert done.returncode == 0 and "applying migrations" not in done.stdout
        engine = create_engine(fresh_database)
        with engine.connect() as conn:
            assert conn.scalar(text("select count(*) from information_schema.tables where table_name='alembic_version'")) == 0
        engine.dispose()

    def test_unreachable_database_fails_fast_without_leaking_the_password(self):
        started = time.time()
        done = run_entrypoint("postgresql+psycopg2://app:s3cret-pass@127.0.0.1:9/nope", "echo", "should-not-run", DB_WAIT_SECONDS="2")
        assert done.returncode != 0 and "not reachable" in done.stderr and "should-not-run" not in done.stdout
        assert "s3cret-pass" not in done.stdout + done.stderr and time.time() - started < 15

    def test_passes_signals_by_exec_not_a_child_process(self):
        assert re.search(r'^exec "\$@"$', (ROOT / "backend/docker-entrypoint.sh").read_text(), re.M)
