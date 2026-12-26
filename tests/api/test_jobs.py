import time

import pytest
from fastapi.testclient import TestClient

from src.api.app import create_app
from src.storage.jobs import JobError, Jobs


def test_jobs(tmp_path):
    app = create_app(db_path=tmp_path / "jobs.db", keys=["one", "two"])
    with TestClient(app) as c:
        assert c.get("/health/ready").status_code == 200
        hd = {"Authorization": "Bearer one", "Idempotency-Key": "k"}
        other = {"Authorization": "Bearer two"}
        body = {"claim": "The archive opened in 2018.", "as_of": "2025-01-01"}
        assert c.post("/v1/checks", json=body).status_code == 401
        first = c.post("/v1/checks", json=body, headers=hd)
        assert first.status_code == 202
        link = "/v1/checks/" + first.json()["job_id"]
        assert c.post("/v1/checks", json=body, headers=hd).json() == first.json()
        assert c.post("/v1/checks", json={"claim": "other"}, headers=hd).status_code == 409
        assert (
            c.post("/v1/checks", json={"claim": "ok", "image_path": "x"}, headers=hd).status_code
            == 422
        )
        assert c.get(link, headers=other).status_code == 404
        assert c.get(link + "/events", headers=other).status_code == 404
        for _ in range(100):
            data = c.get(link, headers=hd).json()
            if data["result"]:
                break
            time.sleep(0.01)
        assert data["status"] == "resolved", data
        assert c.post(link + "/cancel", headers=hd).json() == data
        assert c.get(link + "/events?limit=1", headers=hd).json()[0]["step"] == 1


def test_capacity_cancel_recovery(tmp_path):
    j = Jobs(tmp_path / "jobs.db", 1)
    job, _ = j.submit("a", "one", {})
    attempt, _, _ = j.start(job)
    with pytest.raises(JobError, match="429"):
        j.submit("a", "two", {})
    new = Jobs(j.path)
    assert new.recover() == [job]
    retry, _, _ = new.start(job)
    assert attempt != retry and not new.finish(job, attempt, {"status": "resolved"})
    assert new.cancel("a", job) == new.cancel("a", job)
    assert not new.finish(job, retry, {"status": "resolved"})
