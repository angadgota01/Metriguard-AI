"""REST API tests: authentication, authorisation and the inspection workflow.

These replace the former Streamlit page smoke tests. They drive the same
FastAPI application the web client uses, against the isolated test database.
"""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient


@pytest.fixture(scope="module")
def client():
    from metriguard.api.app import create_app

    with TestClient(create_app()) as c:
        yield c


def login(client: TestClient, username: str, password: str) -> dict:
    r = client.post("/api/auth/login", json={"username": username, "password": password})
    assert r.status_code == 200, r.text
    return r.json()


def test_health_and_meta_are_public(client):
    assert client.get("/api/health").json() == {"status": "ok"}
    meta = client.get("/api/meta").json()
    assert meta["ruleset"]["rule_count"] >= 20
    assert not any(e["key"] == "custom" for e in meta["engines"])
    assert any(e["key"] == "local" for e in meta["engines"])
    assert meta["default_engine"] == "local"
    assert not any(e["key"] in ("gemini", "groq") for e in meta["engines"])


def test_meta_exposes_gemini_and_groq_as_fallback_when_configured(client, monkeypatch):
    from metriguard.core.config import get_settings

    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")
    monkeypatch.setenv("GROQ_API_KEY", "test-groq-key")
    monkeypatch.setenv("CLOUD_FALLBACK", "true")
    monkeypatch.delenv("ENABLE_CLOUD_ENGINES", raising=False)
    get_settings.cache_clear()
    try:
        meta = client.get("/api/meta").json()
        assert meta["default_engine"] == "local"
        keys = {e["key"]: e["label"] for e in meta["engines"]}
        assert "gemini" in keys and "groq" in keys
        assert "Gemini -> Groq fallback" in keys["local"]

        monkeypatch.setenv("ENABLE_CLOUD_ENGINES", "false")
        meta_off = client.get("/api/meta").json()
        keys_off = {e["key"] for e in meta_off["engines"]}
        assert "local" in keys_off
        assert "gemini" not in keys_off and "groq" not in keys_off
    finally:
        get_settings.cache_clear()


def test_ml_metrics_endpoint(client):
    login(client, "inspector", "inspect123")
    r = client.get("/api/ml/metrics")
    assert r.status_code == 200
    data = r.json()
    assert data["available"] is True
    assert data["char_ocr"]["val_accuracy"] >= 0.85
    assert data["field_retriever"]["val_accuracy"] >= 0.90


def test_protected_endpoints_require_a_session(client):
    client.post("/api/auth/logout")
    for path in ("/api/auth/me", "/api/dashboard", "/api/inspections", "/api/violations", "/api/rules"):
        assert client.get(path).status_code == 401, path


def test_wrong_password_is_rejected(client):
    r = client.post("/api/auth/login", json={"username": "inspector", "password": "nope"})
    assert r.status_code == 401
    assert "Invalid" in r.json()["detail"]


def test_viewer_cannot_create_or_review(client):
    me = login(client, "viewer", "viewer123")
    assert "inspection.create" not in me["permissions"]
    r = client.post("/api/inspections/analyze", files=[("files", ("a.png", b"x", "image/png"))])
    assert r.status_code == 403
    assert client.get("/api/admin/users").status_code == 403
    client.post("/api/auth/logout")


def test_upload_validation_rejects_non_images(client):
    login(client, "inspector", "inspect123")
    r = client.post("/api/inspections/analyze", files=[("files", ("evil.png", b"<script>", "image/png"))],
                    data={"categories": ["FRONT"]})
    assert r.status_code == 422


def _scenario_upload(client, key: str):
    scenario = next(s for s in client.get("/api/demo/scenarios").json() if s["key"] == key)
    files, cats = [], []
    for im in scenario["images"]:
        data = client.get(f"/api/demo/scenarios/{key}/images/{im['index']}").content
        files.append(("files", (im["filename"], data, "image/png")))
        cats.append(im["category"])
    return files, cats


def test_full_inspection_workflow(client):
    login(client, "inspector", "inspect123")
    files, cats = _scenario_upload(client, "DEMO_2_MISSING")
    r = client.post("/api/inspections/analyze", files=files, data={
        "categories": cats, "engine": "local", "location": "Test premises",
        "calibration": json.dumps({"enabled": False}), "demo_scenario": "DEMO_2_MISSING",
    })
    assert r.status_code == 201, r.text
    inspection_id = r.json()["id"]

    d = client.get(f"/api/inspections/{inspection_id}").json()
    assert d["verdict"] == "NON_COMPLIANT"
    assert d["location"] == "Test premises"
    assert d["violations"] and d["checks"] and d["images"]
    assert d["meta"]["reliability"] is not None
    assert d["meta"]["partial_illegibility"] is False

    # Images and evidence crops are served.
    img = client.get(f"/api/inspections/{inspection_id}/images/{d['images'][0]['id']}")
    assert img.status_code == 200 and img.headers["content-type"].startswith("image/")

    # Fix-it simulator: baseline matches the stored score; fixing everything lifts it.
    rem = client.get(f"/api/inspections/{inspection_id}/remediation").json()
    assert abs(rem["baseline"]["overall"] - d["scores"]["overall"]) < 0.5
    assert rem["all_fixed"]["overall"] > rem["baseline"]["overall"]
    sim = client.post(f"/api/inspections/{inspection_id}/simulate",
                      json={"fixed": [rem["findings"][0]["rule_id"]]}).json()
    assert sim["projected"]["overall"] >= sim["baseline"]["overall"]
    assert client.get(f"/api/inspections/{inspection_id}/draft.png").content[:8] == b"\x89PNG\r\n\x1a\n"

    # Officer review decision is recorded.
    vid = d["violations"][0]["id"]
    v = client.post(f"/api/violations/{vid}/decision", json={"action": "confirm", "comment": "Verified"}).json()
    assert v["status"] == "CONFIRMED" and v["decisions"][0]["comment"] == "Verified"

    # Once reviewed, an inspector can no longer discard the record.
    assert client.delete(f"/api/inspections/{inspection_id}").status_code == 403

    # Reports are generated, archived and downloadable.
    rep = client.post(f"/api/inspections/{inspection_id}/reports", json={"fmt": "PDF"}).json()
    dl = client.get(f"/api/reports/{rep['id']}/download")
    assert dl.status_code == 200 and dl.content[:4] == b"%PDF"
    assert any(r["id"] == rep["id"] for r in client.get("/api/reports").json())


def test_inspector_may_discard_own_unreviewed_inspection(client):
    login(client, "inspector", "inspect123")
    files, cats = _scenario_upload(client, "DEMO_1_COMPLIANT")
    inspection_id = client.post("/api/inspections/analyze", files=files,
                                data={"categories": cats, "engine": "local"}).json()["id"]
    assert client.delete(f"/api/inspections/{inspection_id}").status_code == 200
    assert client.get(f"/api/inspections/{inspection_id}").status_code == 404


@pytest.mark.parametrize("path", [
    "/api/dashboard", "/api/analytics", "/api/risk", "/api/products", "/api/rules",
    "/api/violations", "/api/inspections", "/api/benchmark", "/api/dataset", "/api/admin/system",
])
def test_read_endpoints_respond(client, path):
    login(client, "admin", "admin123")
    r = client.get(path)
    assert r.status_code == 200, f"{path}: {r.text[:200]}"


def test_admin_user_management(client):
    login(client, "admin", "admin123")
    r = client.post("/api/admin/users", json={
        "username": "newofficer", "password": "secret12", "full_name": "New Officer", "role": "INSPECTOR",
    })
    assert r.status_code == 201
    assert any(u["username"] == "newofficer" for u in client.get("/api/admin/users").json())
    assert client.get("/api/admin/audit").status_code == 200


def test_timestamps_carry_an_offset(client):
    login(client, "admin", "admin123")
    rows = client.get("/api/inspections").json()
    assert rows and rows[0]["created_at"].endswith("+00:00")


def test_admin_can_clear_and_reseed_demo_data(client):
    login(client, "admin", "admin123")
    files, cats = _scenario_upload(client, "DEMO_2_MISSING")
    inspection_id = client.post("/api/inspections/analyze", files=files, data={
        "categories": cats, "engine": "local", "demo_scenario": "DEMO_2_MISSING",
    }).json()["id"]
    vid = client.get(f"/api/inspections/{inspection_id}").json()["violations"][0]["id"]
    client.post(f"/api/violations/{vid}/decision", json={"action": "confirm", "comment": "x"})

    r = client.delete("/api/admin/demo")
    assert r.status_code == 200 and r.json()["removed"] >= 1
    assert client.get(f"/api/inspections/{inspection_id}").status_code == 404
