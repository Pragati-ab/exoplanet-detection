import time

import pandas as pd
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient

from transitlens.service import jobs
from transitlens.service.app import create_app
from transitlens.service.catalogue import Catalogue

REPORT = {"tic_id": 11, "candidates": [], "notes": [], "n_sectors": 1, "n_cadences": 10,
          "baseline_d": 5.0, "stellar": {}}


def toi_table():
    return pd.DataFrame({"tid": [11, 12], "toi": [1.01, 2.01], "tfopwg_disp": ["CP", "FP"],
                         "st_tmag": [9.0, 10.0]})


@pytest.fixture
def client(tmp_path):
    figure = tmp_path / "f.png"
    figure.write_bytes(b"\x89PNG fake")
    web = tmp_path / "web"
    web.mkdir()
    (web / "index.html").write_text("<title>TransitLens</title>", encoding="utf-8")

    def run(tic):
        if tic == 13:
            raise RuntimeError("boom")
        return {**REPORT, "tic_id": tic}, figure

    manager = jobs.JobManager(run, max_workers=1)
    app = create_app(manager, {"name": "test", "n_features": 22}, Catalogue(toi_table()), web)
    with TestClient(app) as c:
        yield c
    manager.shutdown()


def finish(client, job_id):
    for _ in range(300):
        body = client.get(f"/api/analyses/{job_id}").json()
        if body["status"] in ("done", "failed"):
            return body
        time.sleep(0.01)
    raise AssertionError("job did not finish")


def test_submit_poll_and_fetch_the_figure(client):
    response = client.post("/api/analyses", json={"tic_id": 11})
    assert response.status_code == 202
    body = finish(client, response.json()["id"])
    assert body["status"] == "done" and body["report"]["tic_id"] == 11
    figure = client.get(f"/api/analyses/{body['id']}/figure")
    assert figure.status_code == 200 and figure.headers["content-type"] == "image/png"


def test_a_failed_analysis_reports_the_error(client):
    body = finish(client, client.post("/api/analyses", json={"tic_id": "13"}).json()["id"])
    assert body["status"] == "failed" and "RuntimeError" in body["error"]
    assert client.get(f"/api/analyses/{body['id']}/figure").status_code == 404


@pytest.mark.parametrize("payload", [{"tic_id": 0}, {"tic_id": "abc"}, {"tic_id": 10 ** 11},
                                     {"tic_id": 1.5}, {}])
def test_bad_input_is_rejected_with_422(client, payload):
    assert client.post("/api/analyses", json=payload).status_code == 422


def test_unknown_job_and_the_small_endpoints(client):
    assert client.get("/api/analyses/nope").status_code == 404
    assert client.get("/health").json()["status"] == "ok"
    info = client.get("/api/model").json()
    assert info["n_features"] == 22 and "not the probability that a planet exists" in info["scope"]
    page = client.get("/")
    assert page.status_code == 200 and "TransitLens" in page.text


def test_the_toi_catalogue_endpoint_lists_searches_and_validates(client):
    known = client.get("/api/toi", params={"category": "known"}).json()
    assert known["total"] == 1 and known["items"][0]["toi"] == "1.01"
    assert client.get("/api/toi", params={"q": "TOI 2.01"}).json()["items"][0]["tic"] == 12
    assert client.get("/api/toi", params={"category": "planets"}).status_code == 422
    assert client.get("/api/toi", params={"limit": 0}).status_code == 422
    assert client.get("/api/model").json()["catalogue"]["total"] == 2


def test_without_a_catalogue_the_toi_endpoint_says_so(tmp_path):
    app = create_app(jobs.JobManager(lambda tic: ({}, None)), {}, None, tmp_path)
    with TestClient(app) as c:
        assert c.get("/api/toi").status_code == 503
        assert "web interface folder was not found" in c.get("/").text


def test_the_report_endpoint_serves_a_finished_analysis_only(client):
    body = finish(client, client.post("/api/analyses", json={"tic_id": 11}).json()["id"])
    page = client.get(f"/api/analyses/{body['id']}/report", params={"print": 1})
    assert page.status_code == 200 and "TransitLens analysis report" in page.text
    assert client.get("/api/analyses/nope/report").status_code == 404
