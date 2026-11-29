"""Day 16 ATS API: the resume -> parse -> score -> shortlist flow and the error envelope."""

from fastapi.testclient import TestClient

from ats_engine.ats_api import app

client = TestClient(app)


def test_health():
    r = client.get("/api/v1/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_resume_flow():
    r = client.post("/api/v1/resumes", files={"file": ("cv.pdf", b"%PDF-1.4 sample", "application/pdf")})
    assert r.status_code == 202
    job = r.json()["job_id"]
    assert client.get(f"/api/v1/resumes/{job}/status").json()["status"] == "PARSED"
    assert client.get(f"/api/v1/resumes/{job}").json()["skills"]
    r = client.post(f"/api/v1/resumes/{job}/score",
                    json={"job_description": "Backend engineer with Python and SQL experience",
                          "required_skills": ["Python", "SQL", "Docker"]})
    assert r.status_code == 200
    score = client.get(f"/api/v1/resumes/{job}/score").json()
    assert score["breakdown"]["matched_skills"] == ["python", "sql"] and score["overall_score"] == 76.0
    sl = client.post("/api/v1/shortlist", json={"requisition_id": "REQ-1", "job_ids": [job], "threshold_score": 70})
    assert sl.json()["results"][0]["decision"] == "SHORTLISTED"


def test_error_envelope():
    r = client.post("/api/v1/resumes", files={"file": ("cv.txt", b"plain text", "text/plain")})
    assert r.status_code == 415 and r.json()["error"]["code"] == "UNSUPPORTED_FILE_TYPE"
    r = client.get("/api/v1/resumes/no-such-job/status")
    assert r.status_code == 404 and r.json()["error"] == {**r.json()["error"], "code": "NOT_FOUND",
                                                           "job_id": "no-such-job"}
    r = client.get("/api/v1/resumes/no-such-job/score")
    assert r.status_code == 409 and r.json()["error"]["code"] == "JOB_NOT_READY"
