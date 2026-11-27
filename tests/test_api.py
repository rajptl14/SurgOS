import json
import shutil

import pytest
from fastapi.testclient import TestClient

from surgos.api.app import create_app


@pytest.fixture(scope="module")
def client(small_run, tmp_path_factory):
    ws = tmp_path_factory.mktemp("ws")
    shutil.copytree(small_run, ws / "runs" / small_run.name)
    app = create_app(ws)
    return TestClient(app), small_run.name


def _first_sample(c, rid):
    s = c.get(f"/api/runs/{rid}/samples").json()
    return s[0]


def test_health_runs_overview(client):
    c, rid = client
    assert c.get("/api/health").json()["n_runs"] == 1
    runs = c.get("/api/runs").json()
    assert runs[0]["run_id"] == rid and runs[0]["synthetic"] is True
    ov = c.get("/api/overview").json()
    assert ov["n_models"] == 2 and ov["all_synthetic"] and ov["snapshot"][0]["synthetic"]
    assert c.get("/api/runs/nope").status_code == 404


def test_run_detail_samples_and_sample(client):
    c, rid = client
    d = c.get(f"/api/runs/{rid}").json()
    assert set(d["summary"]["per_model"]) == {"SYNTHETIC-faithful", "SYNTHETIC-action_blind"}
    s = _first_sample(c, rid)
    det = c.get(f"/api/runs/{rid}/sample", params={"model": s["model"], "sample": s["sample_id"]}).json()
    assert det["frame_access"] and "fidelity" in det["metrics"]
    assert c.get(f"/api/runs/{rid}/sample", params={"model": s["model"], "sample": "zzz"}).status_code == 404


def test_frames_heatmap_actions(client):
    c, rid = client
    s = _first_sample(c, rid)
    q = {"model": s["model"], "sample": s["sample_id"]}
    for kind in ("gt", "pred"):
        r = c.get(f"/api/runs/{rid}/frame", params={**q, "t": 3, "kind": kind, "overlay": "masks"})
        assert r.status_code == 200 and r.headers["content-type"] == "image/png" and r.content[:4] == b"\x89PNG"
    assert c.get(f"/api/runs/{rid}/frame", params={**q, "t": 999}).status_code == 404
    assert c.get(f"/api/runs/{rid}/frame", params={**q, "t": 1, "kind": "bogus"}).status_code == 400
    assert c.get(f"/api/runs/{rid}/heatmap", params={**q, "t": 5}).content[:4] == b"\x89PNG"
    a = c.get(f"/api/runs/{rid}/actions", params=q).json()
    assert a["available"] and a["physical_available"] and len(a["physical"][0]) == 44 and a["validation"]["ok"]


def test_counterfactual_endpoints(client):
    c, rid = client
    cf = c.get(f"/api/runs/{rid}/counterfactual").json()
    assert cf and cf[0]["results"]
    samples = c.get(f"/api/runs/{rid}/samples").json()
    for s in samples:
        det = c.get(f"/api/runs/{rid}/sample", params={"model": s["model"], "sample": s["sample_id"]}).json()
        if det["counterfactuals_available"]:
            cid = det["counterfactuals_available"][0]["cf_id"]
            r = c.get(f"/api/runs/{rid}/frame", params={"model": s["model"], "sample": s["sample_id"], "t": 2, "kind": f"cf:{cid}"})
            assert r.status_code == 200
            a = c.get(f"/api/runs/{rid}/actions", params={"model": s["model"], "sample": s["sample_id"], "cf": cid}).json()
            assert a["cf"]["cf_id"] == cid
            break
    else:
        pytest.fail("no counterfactual sample found")


def test_failures_reviews_agreement_export(client):
    c, rid = client
    f = c.get(f"/api/runs/{rid}/failures").json()
    assert f and all("detection_id" in x for x in f)
    d = f[0]
    for rev, v in (("alice", "confirm"), ("bob", "confirm")):
        r = c.post(
            f"/api/runs/{rid}/reviews",
            json={"detection_id": d["detection_id"], "reviewer": rev, "verdict": v, "time_spent_ms": 1200, "sample_id": d["sample_id"], "model": d["model"]},
        )
        assert r.status_code == 200
    assert c.post(f"/api/runs/{rid}/reviews", json={"detection_id": d["detection_id"], "reviewer": "alice", "verdict": "nah"}).status_code == 422
    assert c.post(f"/api/runs/{rid}/reviews", json={"detection_id": d["detection_id"], "reviewer": "", "verdict": "confirm"}).status_code == 422
    assert (
        c.post(
            f"/api/runs/{rid}/manual_events",
            json={"sample_id": d["sample_id"], "reviewer": "alice", "category": "discontinuity", "frame_start": 5, "frame_end": 3},
        ).status_code
        == 422
    )
    assert (
        c.post(
            f"/api/runs/{rid}/manual_events",
            json={"sample_id": d["sample_id"], "reviewer": "alice", "category": "discontinuity", "frame_start": 3, "frame_end": 5},
        ).status_code
        == 200
    )
    assert (
        c.post(
            f"/api/runs/{rid}/sessions", json={"sample_id": d["sample_id"], "reviewer": "alice", "started": 10.0, "finished": 20.0, "active_ms": 9000}
        ).status_code
        == 200
    )
    f2 = c.get(f"/api/runs/{rid}/failures").json()
    assert len(next(x for x in f2 if x["detection_id"] == d["detection_id"])["reviews"]) == 2
    ag = c.get(f"/api/runs/{rid}/reviews/agreement").json()
    assert ag["agreement"]["n_reviewers"] == 2 and ag["effort"]["n_sample_sessions"] == 1
    csv = c.get(f"/api/runs/{rid}/reviews/export").text
    assert "alice" in csv and "verdict" in csv.splitlines()[0]


def test_benchmark_compare_exports_report(client):
    c, rid = client
    b = c.get("/api/benchmark").json()
    assert len(b) == 2 and all(x["run_id"] == rid for x in b)
    ds = b[0]["datasets"][0]
    assert c.get("/api/benchmark", params={"dataset": ds}).json()
    assert c.get("/api/benchmark", params={"include_synthetic": False}).json() == []
    r = c.get("/api/compare", params={"run_a": rid, "model_a": "SYNTHETIC-faithful", "run_b": rid, "model_b": "SYNTHETIC-action_blind"})
    assert r.status_code == 200 and r.json()["metrics"]["arc"]["available"]
    for what in ("csv", "summary", "manifest", "config"):
        assert c.get(f"/api/runs/{rid}/export/{what}").status_code == 200
    assert c.get(f"/api/runs/{rid}/export/nothing").status_code == 404
    html = c.get(f"/api/runs/{rid}/report").text
    assert "SurgOS evaluation report" in html


def test_compare_refuses_incompatible(client, tmp_path):
    c, rid = client
    app_ws = c.get("/api/health").json()["workspace"]
    import pathlib

    src = pathlib.Path(app_ws) / "runs" / rid
    dst = pathlib.Path(app_ws) / "runs" / (rid + "-alt")
    shutil.copytree(src, dst)
    m = json.loads((dst / "manifest.json").read_text())
    m["run_id"] = dst.name
    for s in m["signatures"].values():
        s["metric_config_hash"] = "different"
    (dst / "manifest.json").write_text(json.dumps(m))
    from surgos.review.store import Store

    Store(pathlib.Path(app_ws) / "surgos.db").register_run(dst)
    r = c.get("/api/compare", params={"run_a": rid, "model_a": "SYNTHETIC-faithful", "run_b": dst.name, "model_b": "SYNTHETIC-faithful"})
    assert r.status_code == 409 and r.json()["refused"]
    r = c.get("/api/compare", params={"run_a": rid, "model_a": "SYNTHETIC-faithful", "run_b": dst.name, "model_b": "SYNTHETIC-faithful", "force": True})
    assert r.status_code == 200 and r.json()["forced"]


def test_docs_and_meta(client):
    c, _ = client
    assert any(e["tag"] == "cmr_versius" for e in c.get("/api/embodiments").json())
    assert "tool_disappearance" in c.get("/api/categories").json()
    assert c.get("/api/docs/../../etc/passwd").status_code in (404, 200) and "root:" not in c.get("/api/docs/../../etc/passwd").text
