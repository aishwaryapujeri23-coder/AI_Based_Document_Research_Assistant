"""Runs frontend/nginx.conf in a REAL nginx process (skipped if nginx is not installed), in front of a tiny echo server that
stands in for the backend. Only the upstream address and the listen port are rewritten; everything else is the shipped config."""

import json
import os
import re
import shutil
import socket
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import httpx
import pytest

ROOT = Path(__file__).resolve().parent.parent
NGINX = shutil.which("nginx")
pytestmark = pytest.mark.skipif(NGINX is None, reason="nginx is not installed")


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Echo(BaseHTTPRequestHandler):
    """Reflects what the backend would receive. Also emits the security headers the real backend sets (to prove nginx de-duplicates)."""
    received_bytes = 0

    def log_message(self, *a): pass

    def _respond(self):
        length = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(length) if length else b""
        payload = json.dumps({"method": self.command, "path": self.path, "headers": dict(self.headers), "body_bytes": len(body)}).encode()
        self.send_response(200)
        for header, value in (("Content-Type", "application/json"), ("X-Content-Type-Options", "nosniff"), ("X-Frame-Options", "SAMEORIGIN"), ("Referrer-Policy", "no-referrer")):
            self.send_header(header, value)
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    do_GET = do_POST = do_DELETE = _respond


@pytest.fixture(scope="module")
def stack(tmp_path_factory):
    work = tmp_path_factory.mktemp("nginx")
    site = work / "html"
    (site / "assets").mkdir(parents=True)
    (site / "index.html").write_text("<!doctype html><title>SPA</title>")
    (site / "assets" / "app-abc123.js").write_text("console.log(1)")

    echo = ThreadingHTTPServer(("127.0.0.1", 0), Echo)
    threading.Thread(target=echo.serve_forever, daemon=True).start()
    port = free_port()

    conf = (ROOT / "frontend/nginx.conf").read_text()
    conf = conf.replace("listen 8080;", f"listen {port};").replace("/usr/share/nginx/html", str(site)).replace("http://backend:8000", f"http://127.0.0.1:{echo.server_address[1]}")
    (work / "site.conf").write_text(conf)
    # pytest's temp dirs are mode 700; nginx's default worker user (www-data) could not read them when the master runs as root.
    worker_user = "user root;" if os.geteuid() == 0 else ""
    main = f"""
{worker_user} pid {work}/nginx.pid; daemon off; error_log {work}/error.log warn; worker_processes 1;
events {{ worker_connections 64; }}
http {{
  include /etc/nginx/mime.types; access_log off;
  client_body_temp_path {work}/body; proxy_temp_path {work}/proxy; fastcgi_temp_path {work}/fcgi; uwsgi_temp_path {work}/uwsgi; scgi_temp_path {work}/scgi;
  include {work}/site.conf;
}}"""
    (work / "nginx.conf").write_text(main)
    check = subprocess.run([NGINX, "-t", "-c", str(work / "nginx.conf")], capture_output=True, text=True)
    assert check.returncode == 0, check.stderr
    proc = subprocess.Popen([NGINX, "-c", str(work / "nginx.conf")], stderr=subprocess.PIPE)
    for _ in range(50):
        try:
            socket.create_connection(("127.0.0.1", port), 0.2).close()
            break
        except OSError:
            time.sleep(0.1)
    else:
        proc.kill()
        raise RuntimeError("nginx did not start")
    yield f"http://127.0.0.1:{port}"
    proc.terminate()
    proc.wait(timeout=10)
    echo.shutdown()


def get(stack, path, **kw) -> httpx.Response:
    return httpx.get(stack + path, timeout=10, **kw)


def count(response: httpx.Response, name: str) -> int:
    return sum(1 for k, _ in response.headers.multi_items() if k.lower() == name.lower())


class TestStaticSite:
    def test_health_endpoint(self, stack):
        r = get(stack, "/healthz")
        assert (r.status_code, r.text.strip()) == (200, "ok")

    def test_root_serves_the_app_and_is_never_cached(self, stack):
        r = get(stack, "/")
        assert r.status_code == 200 and "<title>SPA</title>" in r.text and "no-cache" in r.headers["cache-control"]

    @pytest.mark.parametrize("path", ["/documents", "/some/deep/client/route", "/chat"])
    def test_client_side_routes_fall_back_to_index_html(self, stack, path):
        r = get(stack, path)
        assert r.status_code == 200 and "<title>SPA</title>" in r.text

    def test_hashed_assets_are_cached_for_a_year_and_missing_assets_404(self, stack):
        ok = get(stack, "/assets/app-abc123.js")
        assert ok.status_code == 200 and "max-age=31536000" in ok.headers["cache-control"] and "javascript" in ok.headers["content-type"]
        assert get(stack, "/assets/nope.js").status_code == 404  # must not silently return index.html for a missing script

    def test_server_version_is_not_disclosed(self, stack):
        assert not re.search(r"\d", get(stack, "/").headers["server"])


class TestSecurityHeaders:
    @pytest.mark.parametrize("path", ["/", "/assets/app-abc123.js", "/healthz", "/api/v1/health"])
    def test_headers_are_present_exactly_once_everywhere(self, stack, path):
        """add_header in a location block would silently drop the server-level ones; this proves it does not."""
        r = get(stack, path)
        for header in ("X-Content-Type-Options", "Referrer-Policy", "X-Frame-Options"):
            assert count(r, header) == 1, f"{header} on {path}: {count(r, header)}"
        assert r.headers["x-content-type-options"] == "nosniff" and r.headers["x-frame-options"] == "SAMEORIGIN"

    def test_csp_is_report_only_so_it_cannot_break_the_ui(self, stack):
        r = get(stack, "/")
        assert "content-security-policy" not in r.headers
        policy = r.headers["content-security-policy-report-only"]
        assert "default-src 'self'" in policy and "frame-src 'self'" in policy and "frame-ancestors 'self'" in policy


class TestApiProxy:
    def test_requests_are_forwarded_with_method_path_and_query_intact(self, stack):
        echoed = get(stack, "/api/v1/documents?limit=5&offset=10").json()
        assert (echoed["method"], echoed["path"]) == ("GET", "/api/v1/documents?limit=5&offset=10")

    def test_client_supplied_x_forwarded_for_is_overwritten_not_appended(self, stack):
        """The backend rate-limits on X-Forwarded-For (TRUST_PROXY_HEADERS=true), so a spoofable header would defeat it."""
        headers = get(stack, "/api/v1/health", headers={"X-Forwarded-For": "6.6.6.6, 7.7.7.7"}).json()["headers"]
        assert headers["X-Forwarded-For"] == "127.0.0.1" and "6.6.6.6" not in json.dumps(headers)

    def test_forwarded_protocol_and_host_are_passed(self, stack):
        headers = get(stack, "/api/v1/health").json()["headers"]
        assert headers["X-Forwarded-Proto"] == "http" and headers["Host"].startswith("127.0.0.1:")

    def test_delete_and_post_are_proxied(self, stack):
        assert httpx.delete(stack + "/api/v1/documents/abc", timeout=10).json()["method"] == "DELETE"
        assert httpx.post(stack + "/api/v1/query", json={"question": "hi"}, timeout=10).json()["body_bytes"] > 0

    def test_non_api_paths_are_never_proxied(self, stack):
        assert "<title>SPA</title>" in get(stack, "/apix/v1/health").text


class TestUploadLimit:
    def upload(self, stack, size):
        return httpx.post(stack + "/api/v1/documents/upload", files={"file": ("a.pdf", b"%PDF-" + b"0" * size, "application/pdf")}, timeout=60)

    def test_uploads_within_the_limit_reach_the_backend_intact(self, stack):
        r = self.upload(stack, 1024 * 1024)
        assert r.status_code == 200 and r.json()["body_bytes"] > 1024 * 1024

    def test_uploads_over_30mb_are_rejected_by_nginx_before_reaching_the_backend(self, stack):
        assert self.upload(stack, 31 * 1024 * 1024).status_code == 413

    def test_nginx_limit_sits_just_above_the_backend_limit(self):
        conf = (ROOT / "frontend/nginx.conf").read_text()
        env = (ROOT / ".env.example").read_text()
        nginx_mb = int(re.search(r"client_max_body_size\s+(\d+)m", conf).group(1))
        backend_mb = int(re.search(r"^MAX_UPLOAD_MB=(\d+)", env, re.M).group(1))
        assert backend_mb < nginx_mb <= backend_mb + 10


class TestConfigHygiene:
    def test_no_location_uses_add_header(self):
        """Documented gotcha: add_header inside a location replaces the inherited server-level headers."""
        conf = (ROOT / "frontend/nginx.conf").read_text()
        for block in re.findall(r"location[^{]*\{(.*?)\n    \}", conf, re.S):
            assert "add_header" not in block

    def test_upstream_name_matches_the_compose_service_and_port(self):
        conf = (ROOT / "frontend/nginx.conf").read_text()
        assert "proxy_pass http://backend:8000;" in conf


class TestRedirectsKeepThePort:
    def test_a_backend_redirect_built_from_the_host_header_points_back_at_the_proxy(self, stack):
        """Starlette redirects /x/ -> /x using the Host header; without the port the browser would be sent to the wrong place."""
        host = get(stack, "/api/v1/documents/").json()["headers"]["Host"]
        assert host == stack.removeprefix("http://")
