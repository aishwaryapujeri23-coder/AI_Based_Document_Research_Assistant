"""`python -m app.mcp.check`: the command documented for verifying the tool server from inside the backend container."""

import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def run_check(url: str, db_env: dict[str, str]) -> subprocess.CompletedProcess:
    env = {**os.environ, **db_env, "MCP_TRANSPORT": "streamable-http", "MCP_SERVER_URL": url, "PYTHONPATH": str(REPO / "backend")}
    return subprocess.run([sys.executable, "-m", "app.mcp.check"], capture_output=True, text=True, env=env, cwd=REPO / "backend", timeout=60)


def test_check_passes_against_a_running_server(http_server, committed_database_url):
    done = run_check(f"{http_server}/mcp", {"DATABASE_URL": committed_database_url, "EMBEDDING_PROVIDER": "hashing"})
    assert done.returncode == 0, done.stdout + done.stderr
    for expected in ("tools advertised", "calculate -> ok=True 15.34", "documents=1", "search_documents -> ok=True", "rejected=True", "MCP OK"):
        assert expected in done.stdout


def test_check_fails_clearly_when_the_server_is_down(committed_database_url):
    done = run_check("http://127.0.0.1:9/mcp", {"DATABASE_URL": committed_database_url, "EMBEDDING_PROVIDER": "hashing"})
    assert done.returncode == 1 and "PROBLEM" in done.stdout
