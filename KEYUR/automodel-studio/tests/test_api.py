"""API tests — REST endpoints, job registry persistence, status polling."""
from __future__ import annotations

import time


class TestAPI:
    def test_health(self, api_client):
        r = api_client.get("/api/health")
        assert r.status_code == 200
        assert r.json()["status"] == "ok"

    def test_stages(self, api_client):
        r = api_client.get("/api/stages")
        assert r.status_code == 200
        assert len(r.json()["stages"]) == 6

    def test_index_served(self, api_client):
        r = api_client.get("/")
        assert r.status_code == 200
        assert "AutoModel" in r.text

    def test_job_lifecycle_via_api(self, api_client, diabetes_csv):
        # Create a job with an uploaded file (fast: classical ML track)
        with open(diabetes_csv, "rb") as fh:
            r = api_client.post(
                "/api/jobs",
                data={"prompt": "Analyze this CSV and build the best model to predict "
                                "whether a person has diabetes.", "mode": "classical_ml"},
                files={"files": ("diabetes.csv", fh, "text/csv")},
            )
        assert r.status_code == 201, r.text
        job_id = r.json()["job_id"]

        # Poll until completed (tabular track is fast)
        deadline = time.time() + 300
        status = None
        while time.time() < deadline:
            s = api_client.get(f"/api/status/{job_id}").json()
            status = s["status"]
            if status in ("completed", "failed"):
                break
            time.sleep(2)
        assert status == "completed", f"job did not complete: {s.get('error')}"

        # Status endpoint exposes stage + logs + decision + profile
        assert s["stage"] == "package"
        assert s["decision"]["track"] == "classical_ml"
        assert s["profile"]["schema"] == "TABULAR_NUMERIC_CATEGORICAL"
        assert len(s["logs"]) > 10

        # Job detail + list
        j = api_client.get(f"/api/jobs/{job_id}").json()
        assert j["job_id"] == job_id
        assert j["status"] == "completed"
        ids = [x["job_id"] for x in api_client.get("/api/jobs").json()["jobs"]]
        assert job_id in ids

        # Downloads
        assert api_client.get(f"/api/jobs/{job_id}/download").status_code == 200
        assert api_client.get(f"/api/jobs/{job_id}/recipe").status_code == 200
        assert api_client.get(f"/api/jobs/{job_id}/eval").status_code == 200

        # Playground proxy: real prediction
        r = api_client.post(f"/api/jobs/{job_id}/proxy/predict",
                            json={"features": {"glucose": 170, "bmi": 34, "age": 52,
                                               "blood_pressure": 80, "insulin": 110}})
        assert r.status_code == 200, r.text
        assert r.json()["prediction"] in (0, 1)

    def test_404_unknown_job(self, api_client):
        assert api_client.get("/api/jobs/nonexistent123").status_code == 404
        assert api_client.get("/api/status/nonexistent123").status_code == 404
