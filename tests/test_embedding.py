"""The opt-in backend switches the VS Code extension sets (see
vscode-extension-plan.md §3): the auth token, the CORS origin regex,
/api/version, and the copilot provider over a fake relay. With none of
them set, the rest of the suite covers that nothing changed."""

from __future__ import annotations

import json
from pathlib import Path
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.testclient import TestClient

import modelmaker.api as api_module
from modelmaker.agent.loop import CopilotLoop, make_loop
from modelmaker.llm import get_provider
from modelmaker.llm.base import DraftContext


@pytest.fixture
def client():
    return TestClient(api_module.app)


# ---- auth token ------------------------------------------------------------


def test_no_token_configured_means_no_auth(client, monkeypatch):
    monkeypatch.delenv("MODELMAKER_AUTH_TOKEN", raising=False)
    assert client.get("/api/registry").status_code == 200


def test_token_required_when_configured(client, monkeypatch):
    monkeypatch.setenv("MODELMAKER_AUTH_TOKEN", "s3cret")
    assert client.get("/api/registry").status_code == 401
    assert client.get("/api/registry", headers={"Authorization": "Bearer wrong"}).status_code == 401
    assert client.get("/api/registry", headers={"Authorization": "Bearer s3cret"}).status_code == 200


def test_query_token_only_for_reads(client, monkeypatch):
    monkeypatch.setenv("MODELMAKER_AUTH_TOKEN", "s3cret")
    assert client.get("/api/registry?token=s3cret").status_code == 200
    # A mutating request can't authenticate by query string.
    assert client.post("/api/project/new?token=s3cret").status_code == 401


def test_health_and_mcp_bridge_stay_open(client, monkeypatch):
    monkeypatch.setenv("MODELMAKER_AUTH_TOKEN", "s3cret")
    assert client.get("/api/health").status_code == 200
    # Reaches the route, which checks its own X-Agent-Token instead.
    assert client.get("/api/agent/mcp/tools").status_code != 401


def test_non_ascii_token_header_is_rejected_not_crashed(client, monkeypatch):
    monkeypatch.setenv("MODELMAKER_AUTH_TOKEN", "s3cret")
    resp = client.get("/api/registry", headers={"Authorization": "Bearer café".encode("latin-1")})
    assert resp.status_code == 401


# ---- CORS ------------------------------------------------------------------


def _cors_app(monkeypatch, regex):
    if regex is None:
        monkeypatch.delenv("MODELMAKER_CORS_ORIGIN_REGEX", raising=False)
    else:
        monkeypatch.setenv("MODELMAKER_CORS_ORIGIN_REGEX", regex)
    app = FastAPI()
    app.add_middleware(CORSMiddleware, **api_module._cors_kwargs())

    @app.get("/x")
    def x():
        return {}

    return TestClient(app)


def test_cors_regex_unset_keeps_dev_origins_only(monkeypatch):
    c = _cors_app(monkeypatch, None)
    assert "allow_origin_regex" not in api_module._cors_kwargs()
    assert c.get("/x", headers={"Origin": "http://localhost:5173"}).headers["access-control-allow-origin"] == "http://localhost:5173"
    assert "access-control-allow-origin" not in c.get("/x", headers={"Origin": "vscode-webview://abc123"}).headers


def test_cors_regex_admits_matching_origin(monkeypatch):
    c = _cors_app(monkeypatch, r"^vscode-webview://[a-z0-9-]+$")
    resp = c.get("/x", headers={"Origin": "vscode-webview://abc123"})
    assert resp.headers["access-control-allow-origin"] == "vscode-webview://abc123"
    assert "access-control-allow-origin" not in c.get("/x", headers={"Origin": "https://evil.example"}).headers


def test_auth_failure_carries_cors_headers(client, monkeypatch):
    # The app's own CORS sits outside the auth check, so a cross-origin
    # client can read the 401. A dev origin is always allowed.
    monkeypatch.setenv("MODELMAKER_AUTH_TOKEN", "s3cret")
    resp = client.get("/api/registry", headers={"Origin": "http://localhost:5173"})
    assert resp.status_code == 401
    assert resp.headers["access-control-allow-origin"] == "http://localhost:5173"


def test_preflight_passes_without_token(client, monkeypatch):
    monkeypatch.setenv("MODELMAKER_AUTH_TOKEN", "s3cret")
    resp = client.options(
        "/api/project/save",
        headers={"Origin": "http://localhost:5173", "Access-Control-Request-Method": "POST"},
    )
    assert resp.status_code == 200


# ---- version ---------------------------------------------------------------


def test_version_reports_package_and_compat_level(client):
    from importlib import metadata

    body = client.get("/api/version").json()
    assert body["api"] == api_module.API_COMPAT_LEVEL
    assert body["version"] == metadata.version("quantology-modelmaker")


# ---- copilot ---------------------------------------------------------------


class FakeRelay:
    """An OpenAI-compatible endpoint like the extension's Copilot relay:
    /models in preference order, scripted /chat/completions replies, and a
    bearer token it checks."""

    def __init__(self, replies, token="relay-token"):
        self.replies = list(replies)
        self.requests: list[dict] = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def _authorized(self):
                if self.headers.get("Authorization") != f"Bearer {token}":
                    self.send_response(401)
                    self.end_headers()
                    return False
                return True

            def _json(self, body):
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps(body).encode())

            def do_GET(self):  # noqa: N802
                if self._authorized():
                    self._json({"data": [
                        {"id": "gpt-4.1", "name": "GPT-4.1", "max_input_tokens": 1000},
                        {"id": "claude-sonnet", "name": "Claude Sonnet", "max_input_tokens": 64000},
                    ]})

            def do_POST(self):  # noqa: N802
                if self._authorized():
                    outer.requests.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
                    self._json(outer.replies.pop(0))

            def log_message(self, *args):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}/v1"

    def close(self):
        self.server.shutdown()


@pytest.fixture
def relay(monkeypatch):
    fake = FakeRelay([])
    monkeypatch.setenv("MODELMAKER_COPILOT_BASE_URL", fake.url)
    monkeypatch.setenv("MODELMAKER_COPILOT_TOKEN", "relay-token")
    monkeypatch.delenv("MODELMAKER_COPILOT_MODEL", raising=False)
    monkeypatch.delenv("MODELMAKER_LLM_MODEL", raising=False)
    yield fake
    fake.close()


def test_copilot_unavailable_outside_vscode(client, monkeypatch):
    monkeypatch.delenv("MODELMAKER_COPILOT_BASE_URL", raising=False)
    monkeypatch.delenv("MODELMAKER_COPILOT_TOKEN", raising=False)
    with pytest.raises(RuntimeError, match="only available .* inside VS Code"):
        get_provider("copilot")
    with pytest.raises(RuntimeError, match="inside VS Code"):
        make_loop("copilot", None, api_base_url="", token="")
    body = client.get("/api/llm/settings").json()
    assert "copilot" in body["providers"]
    assert body["settings"]["copilot"]["available"] is False
    assert "copilot" in body["agent"]["capable_providers"]
    assert client.get("/api/llm/models", params={"provider": "copilot"}).status_code == 400


def test_copilot_settings_and_models_through_relay(client, relay):
    assert client.get("/api/llm/settings").json()["settings"]["copilot"]["available"] is True
    # The relay's order, not sorted: the first is the default.
    assert client.get("/api/llm/models", params={"provider": "copilot"}).json() == {"models": ["gpt-4.1", "claude-sonnet"]}


def test_copilot_provider_drafts_through_relay(relay):
    relay.replies.append({"choices": [{"message": {"content": json.dumps({"code": "def f(df):\n    return df"})}, "finish_reason": "stop"}]})
    provider = get_provider("copilot")
    assert provider.model == "gpt-4.1"
    result = provider.draft(DraftContext(instruction="identity", function_name="f", input_ports={}, param_names=[]))
    assert "return df" in result.code
    assert relay.requests[0]["model"] == "gpt-4.1"


def test_copilot_loop_takes_model_and_context_from_relay(relay):
    loop = make_loop("copilot", "claude-sonnet", api_base_url="", token="")
    assert isinstance(loop, CopilotLoop)
    assert loop.model == "claude-sonnet" and loop.context_tokens == 64000
    assert make_loop("copilot", None, api_base_url="", token="").model == "gpt-4.1"


# ---- assistant views (the VS Code extension's Copilot Chat tools) ----------

DEMO = Path(__file__).resolve().parents[1] / "projects" / "demo_pd_model"


@pytest.fixture
def demo_client(tmp_path, monkeypatch):
    import shutil

    from modelmaker.session import ProjectSession

    shutil.copytree(DEMO, tmp_path / "demo")
    monkeypatch.setattr(api_module, "SESSION", ProjectSession(recovery_path=tmp_path / "r.json"))
    c = TestClient(api_module.app)
    assert c.post("/api/project/load", json={"path": str(tmp_path / "demo")}).status_code == 200
    return c


def test_assistant_graph_lists_blocks_in_run_order(demo_client):
    body = demo_client.get("/api/assistant/graph").json()
    ids = [b["id"] for b in body["blocks"]]
    assert ids[0] == "b_load" and len(ids) == len(body["blocks"]) > 3
    first = body["blocks"][0]
    assert {"status", "params", "outputs", "lane"} <= set(first)
    assert body["lanes"] and body["wires"] and body["running"] is False


def test_assistant_block_catalogue(demo_client):
    tags = demo_client.get("/api/assistant/block_types").json()["tags"]
    assert tags
    tag = tags[0]["tag"] if isinstance(tags[0], dict) else tags[0]
    assert demo_client.get("/api/assistant/block_types", params={"tag": tag}).json()["blocks"]
    doc = demo_client.get("/api/assistant/block_types/train_test_split").json()
    assert "params" in doc or "parameters" in doc
    assert demo_client.get("/api/assistant/block_types/no_such_block").status_code == 404
    # The chat tools may place data sources (the user confirms each edit), so
    # the AI build's "can't add this" note must not reach them.
    staged = demo_client.get("/api/assistant/block_types/stage_csv_parquet").json()
    assert "agent_can_add" not in staged and "why_not" not in staged


def test_assistant_output_is_schema_not_rows(demo_client):
    assert demo_client.get("/api/assistant/output", params={"block": "b_load"}).status_code == 409  # not run yet
    demo_client.post("/api/blocks/b_load/run")
    body = demo_client.get("/api/assistant/output", params={"block": "b_load"}).json()
    assert body["type"] == "dataframe" and body["row_count"] > 0
    assert "rows" not in body and all("name" in c and "dtype" in c for c in body["columns"])


def _run_all(c):
    import time

    assert c.post("/api/run_all").status_code == 200
    for _ in range(600):
        if not c.get("/api/assistant/graph").json()["running"]:
            return
        time.sleep(0.1)
    raise AssertionError("run didn't finish")


def test_assistant_check_on_the_demo(demo_client):
    _run_all(demo_client)
    body = demo_client.get("/api/assistant/check").json()
    assert {"leaks", "suspicious_features", "hints", "ok"} <= set(body)
    assert body["leaks"] == [] and body["ok"] is True
    assert all(isinstance(v, list) and v for v in body["hints"].values())
    one = demo_client.get("/api/assistant/check", params={"block": "b_gini"}).json()
    assert set(one["hints"]) <= {"b_gini"}
    assert demo_client.get("/api/assistant/check", params={"block": "nope"}).status_code == 404


def test_assistant_check_flags_holdout_leakage(demo_client):
    # woe_transform fits and applies in one go: on the test split, it learns from holdout rows.
    added = demo_client.post("/api/blocks", json={"category": "woe_transform", "name": "WoE on test"}).json()
    port = added["inputs"][0]["name"]
    r = demo_client.post("/api/wires", json={"from_block": "b_split", "from_port": "test", "to_block": added["id"], "to_port": port})
    assert r.status_code == 200, r.text
    body = demo_client.get("/api/assistant/check").json()
    assert [lk["block"] for lk in body["leaks"]] == [added["id"]] and body["ok"] is False


def test_assistant_builds_from_an_empty_canvas(demo_client):
    c = demo_client
    c.post("/api/project/new")
    tags = [t["tag"] for t in c.get("/api/assistant/block_types").json()["tags"]]
    assert tags[0] == "data_sources"
    sources = [b["category"] for b in c.get("/api/assistant/block_types", params={"tag": "data_sources"}).json()["blocks"]]
    assert "read_csv" in sources and "demo_credit_data" in sources

    lane = c.post("/api/assistant/lanes", json={"name": "Data"}).json()
    assert c.post("/api/assistant/lanes", json={"name": "data"}).json() == {**lane, "existed": True}
    est = c.post("/api/assistant/lanes", json={"name": "Estimation"}).json()

    load = c.post("/api/assistant/blocks", json={"category": "demo_credit_data", "lane": "Data"}).json()
    split = c.post("/api/assistant/blocks", json={"category": "train_test_split", "lane": est["id"], "params": {"seed": 3}}).json()
    assert load["lane"] == lane["id"] and split["lane"] == est["id"]
    # Inside its own lane's band, below the first lane's.
    assert split["position"]["y"] > load["position"]["y"]

    bad = c.post("/api/assistant/blocks", json={"category": "train_test_split", "params": {"nope": 1}})
    assert bad.status_code == 400 and "its params are" in bad.json()["detail"]
    assert c.post("/api/assistant/blocks", json={"category": "filter", "lane": "Nowhere"}).status_code == 400
    assert c.post("/api/assistant/blocks", json={"category": "no_such"}).status_code == 400

    r = c.post("/api/wires", json={"from_block": load["id"], "from_port": load["outputs"][0].split(":")[0], "to_block": split["id"], "to_port": "df"})
    assert r.status_code == 200, r.text
    _run_all(c)
    assert {b["status"] for b in c.get("/api/assistant/graph").json()["blocks"]} == {"green"}


def test_disk_state_tells_an_outside_edit_from_our_own_save(demo_client, tmp_path):
    c = demo_client
    assert c.get("/api/project/disk_state").json() == {"changed": False, "dirty": False}
    # Our own edit and save: not an outside change.
    c.post("/api/assistant/lanes", json={"name": "Extra"})
    assert c.get("/api/project/disk_state").json() == {"changed": False, "dirty": True}
    assert c.post("/api/project/save", json={}).status_code == 200
    assert c.get("/api/project/disk_state").json() == {"changed": False, "dirty": False}
    # Something else rewrites the file.
    f = tmp_path / "demo" / "model.json"
    f.write_text(f.read_text().replace('"Extra"', '"Renamed elsewhere"'))
    assert c.get("/api/project/disk_state").json()["changed"] is True
    # Reloading makes the file what the session has again.
    c.post("/api/project/load", json={"path": str(tmp_path / "demo")})
    assert c.get("/api/project/disk_state").json() == {"changed": False, "dirty": False}


LAZY_SOURCE = '''"""Loan data sources."""
import polars as pl

BLOCKS = {
    "monthly_panel": {
        "display_name": "Monthly panel",
        "version": 1,
        "block_type": "input",
        "inputs": [],
        "outputs": [{"name": "out", "type": "dataframe", "lazy": True}],
        "form": [{"key": "path", "label": "File", "kind": "path"}],
        "capabilities": ["filesystem"],
    },
}


def monthly_panel(path: str = "panel.csv") -> pl.LazyFrame:
    """Reads the monthly loan panel lazily, only the columns needed."""
    return pl.scan_csv(path).select("loan_id", "period", "dpd")


def _example_monthly_panel():
    import os
    import tempfile

    p = os.path.join(tempfile.mkdtemp(), "p.csv")
    pl.DataFrame({"loan_id": [1, 1], "period": [202001, 202002], "dpd": [0, 30], "extra": ["a", "b"]}).write_csv(p)
    out = monthly_panel(p).collect()
    assert out.columns == ["loan_id", "period", "dpd"] and out.height == 2
'''


def test_block_guide_and_check_for_an_assistant_writing_files(demo_client, block_library_dir, tmp_path):
    c = demo_client
    guide = c.get("/api/assistant/block_guide").json()
    assert guide["library_dir"] == str(block_library_dir) and guide["files"] == []
    assert "BLOCKS = {" in guide["template"]
    assert any("pl.scan_csv" in r and 'engine="streaming"' in r for r in guide["rules"])

    block_library_dir.mkdir(parents=True, exist_ok=True)
    (block_library_dir / "loans.py").write_text(LAZY_SOURCE)
    checked = c.post("/api/assistant/check_block_file", json={"name": "loans.py"}).json()
    assert checked["ok"] is True, checked
    assert checked["examples"]["monthly_panel"]["ok"] is True
    assert c.get("/api/assistant/block_guide").json()["files"] == [{"name": "loans.py", "blocks": ["monthly_panel"]}]

    # A library data source is listed and placeable from the chat tools.
    sources = c.get("/api/assistant/block_types", params={"tag": "data_sources"}).json()["blocks"]
    assert {"category": "monthly_panel", "summary": "Reads the monthly loan panel lazily, only the columns needed.", "library": "loans.py"} in sources
    described = c.get("/api/assistant/block_types/monthly_panel")
    assert described.status_code == 200, described.text
    assert "path" in {p["name"] for p in described.json()["params"]}
    csv = tmp_path / "panel.csv"
    csv.write_text("loan_id,period,dpd,extra\n1,202001,0,a\n")
    placed = c.post("/api/assistant/blocks", json={"category": "monthly_panel", "params": {"path": str(csv)}})
    assert placed.status_code == 200, placed.text
    assert placed.json()["library_block"] is True

    # A broken file says what's wrong; an unknown one lists what's there.
    (block_library_dir / "broken.py").write_text(LAZY_SOURCE.replace("assert out.columns", "assert not out.columns"))
    bad = c.post("/api/assistant/check_block_file", json={"name": "broken.py"}).json()
    assert bad["ok"] is False and bad["examples"]["monthly_panel"]["ok"] is False
    missing = c.post("/api/assistant/check_block_file", json={"name": "nope.py"})
    assert missing.status_code == 404 and "loans.py" in missing.json()["detail"]
