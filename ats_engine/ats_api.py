"""
ATS AI - API Reference Implementation
======================================
Day 16 deliverable: ATS API specification, schemas, and integration flow,
expressed as a runnable FastAPI service.

Endpoints implemented:
    POST   /api/v1/resumes                  -> upload resume, kicks off async pipeline
    GET    /api/v1/resumes/{job_id}/status   -> poll job status
    GET    /api/v1/resumes/{job_id}          -> get parsed candidate data
    POST   /api/v1/resumes/{job_id}/score    -> trigger/re-trigger scoring against a JD
    GET    /api/v1/resumes/{job_id}/score    -> get score result
    POST   /api/v1/shortlist                 -> shortlist candidates for a job requisition
    GET    /api/v1/health                    -> liveness probe

Run locally:
    pip install fastapi uvicorn pydantic python-multipart
    uvicorn ats_engine.ats_api:app --reload     (from the project folder)
    python ats_engine/ats_api.py --serve         (same server; without --serve it lists the endpoints)
"""

from __future__ import annotations

import logging
import time
import uuid
from datetime import datetime
from enum import Enum
from typing import Dict, List, Optional

from fastapi import BackgroundTasks, FastAPI, File, HTTPException, UploadFile, status
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, confloat

# ---------------------------------------------------------------------------
# 1. Logging standard
#    - Structured (key=value) logs, one line per event.
#    - Every log line carries job_id for traceability across services.
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s level=%(levelname)s module=%(name)s %(message)s",
)
logger = logging.getLogger("ats.api")


# ---------------------------------------------------------------------------
# 2. Error standard
#    All errors returned to clients follow one envelope shape so downstream
#    systems can parse failures generically instead of per-endpoint.
# ---------------------------------------------------------------------------
class ErrorCode(str, Enum):
    VALIDATION_ERROR = "VALIDATION_ERROR"
    NOT_FOUND = "NOT_FOUND"
    UNSUPPORTED_FILE_TYPE = "UNSUPPORTED_FILE_TYPE"
    JOB_NOT_READY = "JOB_NOT_READY"
    INTERNAL_ERROR = "INTERNAL_ERROR"


HTTP_STATUS = {   # error code -> HTTP status (Day 16 report, 3.4 Error & Logging Standards)
    ErrorCode.VALIDATION_ERROR: 400,
    ErrorCode.UNSUPPORTED_FILE_TYPE: 415,
    ErrorCode.NOT_FOUND: 404,
    ErrorCode.JOB_NOT_READY: 409,
    ErrorCode.INTERNAL_ERROR: 500,
}


class ApiError(Exception):
    def __init__(self, code: ErrorCode, message: str, job_id: Optional[str] = None):
        self.code = code
        self.message = message
        self.job_id = job_id
        self.http_status = HTTP_STATUS[code]


def error_body(code: ErrorCode, message: str, job_id: Optional[str] = None) -> dict:
    return {
        "error": {
            "code": code.value,
            "message": message,
            "job_id": job_id,
            "timestamp": datetime.utcnow().isoformat() + "Z",
        }
    }


# ---------------------------------------------------------------------------
# 3. Input / Output schemas (request & response contracts)
# ---------------------------------------------------------------------------
class JobStatus(str, Enum):
    RECEIVED = "RECEIVED"
    PARSING = "PARSING"
    PARSED = "PARSED"
    SCORING = "SCORING"
    SCORED = "SCORED"
    SHORTLISTED = "SHORTLISTED"
    REJECTED = "REJECTED"
    FAILED = "FAILED"


class ResumeUploadResponse(BaseModel):
    job_id: str = Field(..., description="Unique id for tracking this resume's pipeline")
    status: JobStatus
    status_url: str
    submitted_at: datetime


class JobStatusResponse(BaseModel):
    job_id: str
    status: JobStatus
    updated_at: datetime
    retry_count: int = 0
    error: Optional[str] = None


class Candidate(BaseModel):
    job_id: str
    full_name: Optional[str] = None
    email: Optional[str] = None
    phone: Optional[str] = None
    total_experience_years: Optional[float] = None
    skills: List[str] = []
    education: List[str] = []
    raw_text_excerpt: Optional[str] = None


class ScoreRequest(BaseModel):
    job_description: str = Field(..., min_length=20, description="Target job description text")
    required_skills: List[str] = Field(default_factory=list)
    weight_skills: confloat(ge=0, le=1) = 0.6
    weight_experience: confloat(ge=0, le=1) = 0.4


class ScoreBreakdown(BaseModel):
    skills_match_pct: float
    experience_match_pct: float
    matched_skills: List[str]
    missing_skills: List[str]


class ScoreResponse(BaseModel):
    job_id: str
    overall_score: confloat(ge=0, le=100)
    breakdown: ScoreBreakdown
    recommendation: str
    scored_at: datetime


class ShortlistRequest(BaseModel):
    requisition_id: str
    job_ids: List[str] = Field(..., min_length=1)
    threshold_score: confloat(ge=0, le=100) = 70.0


class ShortlistResult(BaseModel):
    job_id: str
    decision: JobStatus
    overall_score: Optional[float] = None


class ShortlistResponse(BaseModel):
    requisition_id: str
    results: List[ShortlistResult]


# ---------------------------------------------------------------------------
# 4. In-memory "datastore" and async job simulation
#    (Swap for a real DB + queue such as Postgres + SQS/Celery/RQ in prod.)
# ---------------------------------------------------------------------------
JOBS: Dict[str, dict] = {}
CANDIDATES: Dict[str, Candidate] = {}
SCORES: Dict[str, ScoreResponse] = {}

ALLOWED_CONTENT_TYPES = {
    "application/pdf",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
}
MAX_RETRIES = 3


def _touch_job(job_id: str, new_status: JobStatus, error: Optional[str] = None) -> None:
    JOBS[job_id]["status"] = new_status
    JOBS[job_id]["updated_at"] = datetime.utcnow()
    if error:
        JOBS[job_id]["error"] = error
    logger.info("job_status_change job_id=%s status=%s", job_id, new_status.value)


def _run_with_retries(job_id: str, stage: str, fn, *args) -> bool:
    """Async-job-handling standard: retry with a hard cap, log every attempt,
    move to FAILED with the last error once retries are exhausted."""
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            fn(*args)
            return True
        except Exception as exc:  # noqa: BLE001 - deliberately broad at job boundary
            JOBS[job_id]["retry_count"] += 1
            logger.warning(
                "job_stage_retry job_id=%s stage=%s attempt=%s error=%s",
                job_id, stage, attempt, str(exc),
            )
            time.sleep(0.05 * attempt)  # simple backoff
    _touch_job(job_id, JobStatus.FAILED, error=f"{stage} failed after {MAX_RETRIES} retries")
    logger.error("job_stage_failed job_id=%s stage=%s", job_id, stage)
    return False


def _parse_resume(job_id: str, filename: str) -> None:
    _touch_job(job_id, JobStatus.PARSING)

    def _do_parse():
        # Placeholder for real extraction (e.g. spaCy / pdfplumber / docx parser).
        CANDIDATES[job_id] = Candidate(
            job_id=job_id,
            full_name="Extracted Candidate",
            email="candidate@example.com",
            total_experience_years=4.5,
            skills=["Python", "FastAPI", "SQL", "REST API design"],
            education=["B.Tech Computer Science"],
            raw_text_excerpt=f"...parsed content of {filename}...",
        )

    if _run_with_retries(job_id, "parsing", _do_parse):
        _touch_job(job_id, JobStatus.PARSED)


def _score_resume(job_id: str, req: ScoreRequest) -> None:
    _touch_job(job_id, JobStatus.SCORING)

    def _do_score():
        candidate = CANDIDATES.get(job_id)
        if candidate is None:
            raise ApiError(ErrorCode.JOB_NOT_READY, "Resume not parsed yet", job_id)

        req_skills = {s.lower() for s in req.required_skills}
        cand_skills = {s.lower() for s in candidate.skills}
        matched = sorted(req_skills & cand_skills)
        missing = sorted(req_skills - cand_skills)
        skills_pct = (len(matched) / len(req_skills) * 100) if req_skills else 100.0
        exp_pct = min((candidate.total_experience_years or 0) / 5.0, 1.0) * 100

        overall = round(
            skills_pct * req.weight_skills + exp_pct * req.weight_experience, 2
        )
        SCORES[job_id] = ScoreResponse(
            job_id=job_id,
            overall_score=overall,
            breakdown=ScoreBreakdown(
                skills_match_pct=round(skills_pct, 2),
                experience_match_pct=round(exp_pct, 2),
                matched_skills=matched,
                missing_skills=missing,
            ),
            recommendation="shortlist" if overall >= 70 else "review",
            scored_at=datetime.utcnow(),
        )

    if _run_with_retries(job_id, "scoring", _do_score):
        _touch_job(job_id, JobStatus.SCORED)


# ---------------------------------------------------------------------------
# 5. FastAPI app + routes
# ---------------------------------------------------------------------------
app = FastAPI(
    title="ATS AI API",
    version="1.0.0",
    description="REST API for resume upload, parsing, scoring, and shortlisting.",
)


@app.exception_handler(ApiError)
async def api_error_handler(_, exc: ApiError):
    logger.error("api_error code=%s message=%s job_id=%s", exc.code, exc.message, exc.job_id or "n/a")
    return JSONResponse(status_code=exc.http_status, content=error_body(exc.code, exc.message, exc.job_id))


@app.get("/api/v1/health", tags=["ops"])
def health():
    return {"status": "ok", "time": datetime.utcnow().isoformat() + "Z"}


@app.post(
    "/api/v1/resumes",
    response_model=ResumeUploadResponse,
    status_code=status.HTTP_202_ACCEPTED,
    tags=["resumes"],
)
def upload_resume(background_tasks: BackgroundTasks, file: UploadFile = File(...)):
    if file.content_type not in ALLOWED_CONTENT_TYPES:
        raise ApiError(
            ErrorCode.UNSUPPORTED_FILE_TYPE,
            f"Unsupported content type: {file.content_type}. Use PDF or DOCX.",
            None,
        )

    job_id = str(uuid.uuid4())
    now = datetime.utcnow()
    JOBS[job_id] = {"status": JobStatus.RECEIVED, "updated_at": now, "retry_count": 0, "error": None}
    logger.info("resume_received job_id=%s filename=%s", job_id, file.filename)

    # Async job handling: enqueue parsing to run out-of-band; caller gets 202 immediately.
    background_tasks.add_task(_parse_resume, job_id, file.filename)

    return ResumeUploadResponse(
        job_id=job_id,
        status=JobStatus.RECEIVED,
        status_url=f"/api/v1/resumes/{job_id}/status",
        submitted_at=now,
    )


@app.get("/api/v1/resumes/{job_id}/status", response_model=JobStatusResponse, tags=["resumes"])
def get_status(job_id: str):
    job = JOBS.get(job_id)
    if not job:
        raise ApiError(ErrorCode.NOT_FOUND, "job_id not found", job_id)
    return JobStatusResponse(
        job_id=job_id,
        status=job["status"],
        updated_at=job["updated_at"],
        retry_count=job["retry_count"],
        error=job["error"],
    )


@app.get("/api/v1/resumes/{job_id}", response_model=Candidate, tags=["resumes"])
def get_candidate(job_id: str):
    candidate = CANDIDATES.get(job_id)
    if not candidate:
        raise ApiError(ErrorCode.JOB_NOT_READY, "Resume parsing not complete", job_id)
    return candidate


@app.post("/api/v1/resumes/{job_id}/score", response_model=JobStatusResponse, tags=["scoring"])
def trigger_score(job_id: str, req: ScoreRequest, background_tasks: BackgroundTasks):
    job = JOBS.get(job_id)
    if not job:
        raise ApiError(ErrorCode.NOT_FOUND, "job_id not found", job_id)
    if job["status"] not in (JobStatus.PARSED, JobStatus.SCORED, JobStatus.SHORTLISTED, JobStatus.REJECTED):
        raise ApiError(ErrorCode.JOB_NOT_READY, "Resume must be PARSED before scoring", job_id)

    background_tasks.add_task(_score_resume, job_id, req)
    return JobStatusResponse(
        job_id=job_id, status=JobStatus.SCORING, updated_at=datetime.utcnow(),
        retry_count=job["retry_count"], error=None,
    )


@app.get("/api/v1/resumes/{job_id}/score", response_model=ScoreResponse, tags=["scoring"])
def get_score(job_id: str):
    score = SCORES.get(job_id)
    if not score:
        raise ApiError(ErrorCode.JOB_NOT_READY, "Score not available yet", job_id)
    return score


@app.post("/api/v1/shortlist", response_model=ShortlistResponse, tags=["shortlisting"])
def shortlist(req: ShortlistRequest):
    results: List[ShortlistResult] = []
    for job_id in req.job_ids:
        score = SCORES.get(job_id)
        if not score:
            results.append(ShortlistResult(job_id=job_id, decision=JobStatus.FAILED, overall_score=None))
            continue
        decision = JobStatus.SHORTLISTED if score.overall_score >= req.threshold_score else JobStatus.REJECTED
        if job_id in JOBS:
            _touch_job(job_id, decision)
        results.append(ShortlistResult(job_id=job_id, decision=decision, overall_score=score.overall_score))

    logger.info("shortlist_run requisition_id=%s candidates=%s", req.requisition_id, len(req.job_ids))
    return ShortlistResponse(requisition_id=req.requisition_id, results=results)


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Day 16 - ATS API (FastAPI)")
    ap.add_argument("--serve", action="store_true", help="start the API server (uvicorn)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    a = ap.parse_args()
    if a.serve:
        import uvicorn

        uvicorn.run(app, host=a.host, port=a.port)
    else:
        for route in app.routes:
            for method in sorted(getattr(route, "methods", None) or []):
                print(f"{method:<7}{route.path}")
        print(f"\nstart the server with: python ats_api.py --serve  (docs at http://{a.host}:{a.port}/docs)")
