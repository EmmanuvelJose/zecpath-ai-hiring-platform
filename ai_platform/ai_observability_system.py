"""
Day 61 - AI Monitoring & Observability Design
=============================================
Zecpath AI Recruitment Platform. Days 8-57 built and stabilized the AI engines (release zecpath-ai 1.1.0-stable),
Day 59 put them behind one API gateway and Day 60 made that stack fast. Day 61 makes it observable: every API call,
model output, error, job and decision leaves a structured, privacy-safe record that can be searched, measured,
alerted on and audited, so the team can track, debug and monitor the AI system in production.

Nothing upstream is edited. Day 60 is loaded by path (it loads Day 59 -> Days 8-57). ObservedGateway subclasses the
Day 60 OptimizedGateway and adds telemetry around the same request pipeline; the build checks that the instrumented
gateway gives the 11 cohort candidates the same decisions Day 59 recorded.

One file covers the three Day 61 deliverables:

  1) AI observability plan       -> OBJECTIVES, SIGNALS, METRICS (response time, accuracy, failure rates, pipeline,
       saturation, governance), KPIS, SLOS with error budgets, ALERT_RULES (multi-window burn rates, breaker,
       freshness, drift, accuracy, audit, privacy, security) with ROUTING and RUNBOOKS. AlertEngine evaluates the
       rules on a simulated production week with 7 injected incidents, next to a naive threshold rule set.
  2) Logging structure           -> LOG_STREAMS (api, model, error, job, audit), one envelope + a JSON Schema per
       stream, StructuredLogger (redaction, validation, sampling, levels), Tracer (W3C traceparent; spans over
       gateway -> AI service -> engine stage, async jobs joined to the request trace), MetricsRegistry (Prometheus
       histograms, cardinality guard), DecisionAuditLog (hash chain, HMAC, signed checkpoints, tamper tests,
       decision lineage)
  3) Monitoring dashboard design -> DASHBOARDS D1 hiring pipeline (candidate processing stats), D2 interview
       outcomes (interview success rates), D3 AI service health, D4 model quality & drift, D5 decision audit:
       panels, PromQL, thresholds, audiences, privacy rules, and a snapshot computed from the instrumented run and
       the simulated week

Usage
-----
  python ai_observability_system.py                  # full build -> ai_observability_spec.json (~1 min)
  python ai_observability_system.py --run            # instrumented cohort run: logs, traces, metrics, audit
  python ai_observability_system.py --logs DIR       # same, and write the JSONL streams + metrics.prom to DIR
  python ai_observability_system.py --explain E09    # decision lineage of one candidate (audit + logs + traces)
  python ai_observability_system.py --alerts         # production-week simulation + alert evaluation only
  python ai_observability_system.py --dashboard D2   # one dashboard: panels and snapshot values (after a build)
  python ai_observability_system.py --selftest

Exit codes: 0 success, 1 a check failed, 2 setup error.
"""
import argparse
import bisect
import collections
import contextlib
import contextvars
import datetime as dt
import hashlib
import hmac
import importlib.util
import json
import math
import os
import random
import re
import sys
import threading
import time

VERSION = "1.0.0"
SPEC_ID = "zecpath/observability/1.0"
OUT_FILE = "ai_observability_spec.json"
AS_OF = "2026-10-22"
DAY60 = ("ai_platform", "performance_scaling_engine.py")
DAY59_JSON = ("data", "ai_platform_data", "day_59", "ai_api_integration_spec.json")
LOG_SCHEMA = "zecpath.log/1"
SEED = 6101
# Upstream loaders read some files by a fixed name. A file renamed after its day was delivered is found again here:
# in memory, only when the old name is missing and the new file carries the expected schema id.
INPUT_ALIASES = {("data", "scoring_data", "day_54", "optimization_report.json"):
                 ("optimization_refinement_report.json", "zecpath/optimization-report/1.0")}
ALIASES_USED = []


class SetupError(RuntimeError):
    pass


def find_root():
    here = os.path.dirname(os.path.abspath(__file__))
    for c in (here, os.path.dirname(here), os.path.dirname(os.path.dirname(here)), os.getcwd()):
        if os.path.isfile(os.path.join(c, *DAY60)):
            return c
    raise SetupError("Day 60 performance_scaling_engine.py not found (expected under 'ai_platform/')")


def _load(parts, name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(find_root(), *parts))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod

_LAYOUT_FILE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "utils", "layout.py")


def _layout():
    """utils/layout.py of this repository: the day of every file and the path it had in the day folders."""
    if "zecpath_layout" not in sys.modules:
        spec = importlib.util.spec_from_file_location("zecpath_layout", _LAYOUT_FILE)
        mod = importlib.util.module_from_spec(spec)
        sys.modules["zecpath_layout"] = mod
        spec.loader.exec_module(mod)
    return sys.modules["zecpath_layout"]


def _schema_id(path):
    try:
        with open(path, encoding="utf-8") as f:
            m = re.search(r'"schema"\s*:\s*"([^"]+)"', f.read(4096))
        return m.group(1) if m else None
    except OSError:
        return None


def _install_aliases(d56mod):
    """Wrap the Day 56 module loader: after a day module is loaded, point its SRC entries at renamed files."""
    orig = d56mod.load_module
    if getattr(orig, "zecpath61", False):
        return

    def load_module(root, key, name=None):
        mod = orig(root, key, name)
        src = getattr(mod, "SRC", None)
        if isinstance(src, dict):
            for k, parts in list(src.items()):
                alias = INPUT_ALIASES.get(tuple(parts)) if isinstance(parts, (tuple, list)) else None
                if alias and not os.path.isfile(os.path.join(root, *parts)):
                    new = tuple(parts[:-1]) + (alias[0],)
                    if _schema_id(os.path.join(root, *new)) == alias[1]:
                        src[k] = new
                        ALIASES_USED.append({"loader": key, "key": k, "expected": "/".join(parts), "used": "/".join(new)})
        return mod
    load_module.zecpath61 = True
    d56mod.load_module = load_module


d60 = d59 = d57 = d56 = None
_SETUP_ERROR = None
try:
    d60 = _load(DAY60, "zecpath61_d60")
    if d60.d59 is None:
        raise SetupError(d60._SETUP_ERROR)
    d59, d57, d56 = d60.d59, d60.d57, d60.d56
    _install_aliases(d56)
except Exception as _e:                                 # reported by main() with exit code 2
    d60 = d59 = d57 = d56 = None
    _SETUP_ERROR = f"{type(_e).__name__}: {_e}"

ZError = d57.ZError if d57 else Exception
RELEASE = d57.RELEASE if d57 else "zecpath-ai 1.1.0-stable"


def sha(x, n=16):
    if not isinstance(x, (bytes, bytearray)):
        x = str(x).encode("utf-8")
    return hashlib.sha256(x).hexdigest()[:n]


def canon(o):
    return json.dumps(o, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False, default=str)


def pct(xs, p):
    if not xs:
        return None
    s = sorted(xs)
    k = (len(s) - 1) * p / 100
    lo, hi = int(math.floor(k)), int(math.ceil(k))
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def summ(xs, nd=2):
    if not xs:
        return {"n": 0}
    return {"n": len(xs), "p50": round(pct(xs, 50), nd), "p95": round(pct(xs, 95), nd), "p99": round(pct(xs, 99), nd),
            "max": round(max(xs), nd)}


# ---------------------------------------------------------------------------
# 1) AI observability plan: what we must be able to answer, with which signals
# ---------------------------------------------------------------------------
OBJECTIVES = [
    {"id": "O1", "question": "Is every AI API up and fast enough for candidates, recruiters and partners?",
     "signals": "RED metrics per endpoint (M-01, M-11), SLO-1..3", "dashboard": "D3"},
    {"id": "O2", "question": "Are the AI outputs right, and still right after a release?",
     "signals": "AI-human agreement (M-06), panel and gold-set evaluations (M-07, M-08), calibration (M-10)",
     "dashboard": "D4"},
    {"id": "O3", "question": "Why did this candidate get this recommendation, and who confirmed it?",
     "signals": "decision audit log + model-output logs + trace, joined by application_id / trace_id", "dashboard": "D5"},
    {"id": "O4", "question": "Is a model drifting, or treating a group differently?",
     "signals": "score PSI (M-09), selection-rate ratio (M-30)", "dashboard": "D4"},
    {"id": "O5", "question": "Where are candidates waiting, and how many pass each interview round?",
     "signals": "pipeline events (M-20), round outcomes (M-21), lead times (M-05), queue (M-18, M-19)",
     "dashboard": "D1, D2"},
    {"id": "O6", "question": "When something fails: which request, which engine, which line, how often?",
     "signals": "error logs with code / fingerprint / where, spans, error groups", "dashboard": "D3"},
]

SIGNALS = {
    "logs": {"what": "structured JSON records in 5 streams (api, model, error, job, audit), one envelope",
             "collect": "JSON on stdout -> OpenTelemetry Collector (filelog receiver, redaction, routing)",
             "store": "Loki or OpenSearch hot 30 d -> object storage (cold) per stream retention",
             "query": "by trace_id, application_id, request_id, code, fingerprint"},
    "metrics": {"what": "counters, histograms, gauges with low-cardinality labels (30 metrics)",
                "collect": "OpenTelemetry SDK -> Prometheus scrape / remote write (15 s)",
                "store": "Prometheus 15 d raw, Mimir / Thanos 400 d downsampled (5 m)",
                "query": "PromQL: rates, ratios, histogram_quantile, burn rates"},
    "traces": {"what": "spans over gateway -> AI service -> engine stage; jobs and webhooks join the request trace",
               "collect": "OTLP, W3C traceparent propagated in headers and job payloads",
               "store": "Tempo / Jaeger 14 d, tail-sampled (all errors and slow traces, 10% of the rest)",
               "query": "trace_id from any log line or audit entry"},
    "audit": {"what": "decision audit log: append-only, hash-chained, HMAC-signed, signed checkpoints",
              "collect": "synchronous append with the decision write (same transaction / outbox)",
              "store": "WORM object storage (S3 Object Lock, compliance mode) in monthly sealed segments",
              "query": "by application_id / decision_id; verify() before any export"},
    "events": {"what": "domain events from the Day 59 outbox (resume.parsed ... decision.finalized)",
               "collect": "the outbox publisher increments pipeline metrics", "store": "metrics only",
               "query": "funnel, round outcomes, recommendation mix (D1, D2)"},
}

TELEMETRY_PIPELINE = [
    {"layer": "Instrument", "parts": ["ObservedGateway (Day 60 gateway subclass)", "AI service + engine spans",
                                      "worker and webhook hooks", "decision audit append"]},
    {"layer": "Collect", "parts": ["OpenTelemetry Collector: batch", "redact (second pass) + PII detector",
                                   "schema check -> quarantine", "tail sampling", "route by stream"]},
    {"layer": "Store", "parts": ["logs: Loki / OpenSearch + cold object storage", "metrics: Prometheus + Mimir",
                                 "traces: Tempo", "audit: WORM bucket + checkpoint anchor"]},
    {"layer": "Use", "parts": ["Grafana dashboards D1-D5", "Alertmanager -> PagerDuty / Slack / Jira",
                               "audit verifier + lineage API", "weekly SLO and model-quality review"]},
]

LAT_BUCKETS_MS = (0.25, 0.5, 1, 2.5, 5, 10, 25, 50, 100, 250, 500, 1000, 2500, 5000, 10000, 30000, 60000)
WAIT_BUCKETS_S = (1, 5, 15, 30, 60, 120, 300, 600, 1800, 3600)
LEAD_BUCKETS_H = (0.01, 0.1, 1, 6, 24, 48, 96, 168, 336)
CONF_BUCKETS = (50, 60, 70, 80, 90, 95, 100)
FORBIDDEN_LABELS = {"application_id", "candidate", "candidate_ref", "request_id", "trace_id", "user", "email", "job_id"}
MAX_SERIES = 500


def _m(mid, name, mtype, family, labels, unit, help_, buckets=None):
    return name, {"id": mid, "name": name, "type": mtype, "family": family, "labels": list(labels), "unit": unit,
                  "help": help_, **({"buckets": list(buckets)} if buckets else {})}


METRICS = dict([
    _m("M-01", "zecpath_http_request_duration_ms", "histogram", "response_time", ["endpoint", "method", "status_class"],
       "ms", "API latency per endpoint, measured at the gateway", LAT_BUCKETS_MS),
    _m("M-02", "zecpath_ai_inference_duration_ms", "histogram", "response_time", ["service", "operation"], "ms",
       "engine time per AI inference", LAT_BUCKETS_MS),
    _m("M-03", "zecpath_job_run_duration_ms", "histogram", "response_time", ["kind"], "ms", "async job run time",
       LAT_BUCKETS_MS),
    _m("M-04", "zecpath_job_queue_wait_seconds", "histogram", "response_time", ["kind"], "s",
       "time a job waited after it became due", WAIT_BUCKETS_S),
    _m("M-05", "zecpath_stage_lead_time_hours", "histogram", "response_time", ["stage"], "h",
       "time an application spends in each hiring stage", LEAD_BUCKETS_H),
    _m("M-06", "zecpath_decision_reviews_total", "counter", "accuracy", ["agreement", "ai_category", "final_category"],
       "1", "human reviews of AI recommendations (agree / override)"),
    _m("M-07", "zecpath_round_label_agreement_total", "counter", "accuracy", ["round", "agree"], "1",
       "release evaluation: AI round label vs reviewer-panel label"),
    _m("M-08", "zecpath_gold_eval_agreement_ratio", "gauge", "accuracy", ["suite"], "ratio",
       "gold-set regression: share of answers graded like the reviewers"),
    _m("M-09", "zecpath_score_drift_psi", "gauge", "accuracy", ["model"], "PSI",
       "population stability index of a score, trailing 24 h vs reference week"),
    _m("M-10", "zecpath_decision_confidence", "histogram", "accuracy", ["category"], "0-100",
       "decision confidence (calibration against agreement)", CONF_BUCKETS),
    _m("M-11", "zecpath_http_requests_total", "counter", "failure", ["endpoint", "status_class", "code"], "1",
       "API requests by outcome and error code"),
    _m("M-12", "zecpath_ai_calls_total", "counter", "failure", ["service", "outcome"], "1",
       "AI service calls: ok, ok_after_retry, error, fast_fail"),
    _m("M-13", "zecpath_ai_errors_total", "counter", "failure", ["service", "code"], "1", "AI call errors by code"),
    _m("M-14", "zecpath_jobs_total", "counter", "failure", ["kind", "outcome"], "1",
       "async job attempts: succeeded, retry_scheduled, failed, dead_lettered"),
    _m("M-15", "zecpath_webhook_deliveries_total", "counter", "failure", ["outcome"], "1",
       "webhook delivery attempts: delivered, retry_scheduled, dead_lettered"),
    _m("M-16", "zecpath_fail_safe_decisions_total", "counter", "failure", ["stage"], "1",
       "Day 57 fail-safe Holds (a person decides instead of the AI)"),
    _m("M-17", "zecpath_circuit_breaker_state", "gauge", "saturation", ["service"], "0/1/2",
       "breaker state: 0 closed, 1 half-open, 2 open"),
    _m("M-18", "zecpath_queue_depth", "gauge", "saturation", ["state"], "jobs", "jobs per state"),
    _m("M-19", "zecpath_job_oldest_queued_seconds", "gauge", "saturation", ["kind"], "s",
       "age of the oldest due job that has not started"),
    _m("M-20", "zecpath_pipeline_events_total", "counter", "pipeline", ["type", "requisition"], "1",
       "hiring pipeline events (application.received + Day 59 outbox events)"),
    _m("M-21", "zecpath_round_outcomes_total", "counter", "pipeline", ["round", "label", "requisition"], "1",
       "round results by label (advance / review / reject, integrity tags)"),
    _m("M-22", "zecpath_decisions_total", "counter", "pipeline", ["category", "rule"], "1",
       "AI recommendations by category and rule"),
    _m("M-23", "zecpath_consent_routes_total", "counter", "pipeline", ["stage", "route"], "1",
       "AI route vs human alternative (consent gate)"),
    _m("M-24", "zecpath_audit_entries_total", "counter", "governance", ["type"], "1", "decision audit log entries"),
    _m("M-25", "zecpath_audit_verify_ok", "gauge", "governance", [], "0/1", "last audit chain verification passed"),
    _m("M-26", "zecpath_log_records_total", "counter", "governance", ["stream", "level"], "1", "log records written"),
    _m("M-27", "zecpath_log_redactions_total", "counter", "governance", ["rule"], "1", "values removed or masked"),
    _m("M-28", "zecpath_log_schema_violations_total", "counter", "governance", ["stream"], "1",
       "records that failed their stream schema (quarantined)"),
    _m("M-29", "zecpath_log_pii_leaks_total", "counter", "governance", [], "1",
       "PII detector hits after redaction (must stay 0)"),
    _m("M-30", "zecpath_selection_rate_ratio", "gauge", "accuracy", ["attribute"], "ratio",
       "lowest / highest group selection rate (four-fifths rule, consented data, n >= 30 per group)"),
])
METRIC_BY_ID = {v["id"]: v for v in METRICS.values()}
for _spec in METRICS.values():
    assert not FORBIDDEN_LABELS & set(_spec["labels"]), _spec["name"]

# The three metric families the task names, with the exact definitions dashboards and alerts use.
KPIS = [
    {"id": "K-01", "family": "response_time", "name": "p95 API latency per endpoint", "metrics": ["M-01"],
     "promql": "histogram_quantile(0.95, sum by (le, endpoint) (rate(zecpath_http_request_duration_ms_bucket[5m])))",
     "target": "<= endpoint SLO (Day 59 slo_p95_ms: 20-1000 ms)"},
    {"id": "K-02", "family": "response_time", "name": "p95 inference time per AI operation", "metrics": ["M-02"],
     "promql": "histogram_quantile(0.95, sum by (le, operation) (rate(zecpath_ai_inference_duration_ms_bucket[5m])))",
     "target": "real-time answers <= 300 ms"},
    {"id": "K-03", "family": "response_time", "name": "async freshness: oldest due job", "metrics": ["M-19"],
     "promql": "max by (kind) (zecpath_job_oldest_queued_seconds)", "target": "<= 120 s resume, <= 900 s interview"},
    {"id": "K-04", "family": "accuracy", "name": "AI-human agreement (last 200 reviews)", "metrics": ["M-06"],
     "promql": "sum(increase(zecpath_decision_reviews_total{agreement=\"agree\"}[30d])) / "
               "sum(increase(zecpath_decision_reviews_total[30d]))", "target": ">= 80%"},
    {"id": "K-05", "family": "accuracy", "name": "override rate by AI category", "metrics": ["M-06"],
     "promql": "sum by (ai_category) (increase(zecpath_decision_reviews_total{agreement=\"override\"}[7d])) / "
               "sum by (ai_category) (increase(zecpath_decision_reviews_total[7d]))", "target": "<= 20% per category"},
    {"id": "K-06", "family": "accuracy", "name": "gold-set and panel agreement per release", "metrics": ["M-07", "M-08"],
     "promql": "zecpath_gold_eval_agreement_ratio{suite=\"day47_gold\"}", "target": ">= 30/32 (release gate)"},
    {"id": "K-07", "family": "accuracy", "name": "score drift PSI", "metrics": ["M-09"],
     "promql": "max by (model) (zecpath_score_drift_psi)", "target": "< 0.10 stable, 0.10-0.20 watch, > 0.20 act"},
    {"id": "K-08", "family": "failure", "name": "API failure rate (5xx) per AI API", "metrics": ["M-11"],
     "promql": "sum by (service) (rate(zecpath_http_requests_total{status_class=\"5xx\"}[5m])) / "
               "sum by (service) (rate(zecpath_http_requests_total[5m]))", "target": "<= 0.5% (SLO-1)"},
    {"id": "K-09", "family": "failure", "name": "AI call failure and retry rate", "metrics": ["M-12", "M-13"],
     "promql": "sum by (service) (rate(zecpath_ai_calls_total{outcome=~\"error|fast_fail\"}[10m])) / "
               "sum by (service) (rate(zecpath_ai_calls_total[10m]))", "target": "< 1%; retries < 2%"},
    {"id": "K-10", "family": "failure", "name": "job failure / dead-letter rate", "metrics": ["M-14"],
     "promql": "sum(rate(zecpath_jobs_total{outcome=~\"failed|dead_lettered\"}[1h])) / sum(rate(zecpath_jobs_total[1h]))",
     "target": "< 0.5%, dead letters = 0"},
    {"id": "K-11", "family": "failure", "name": "webhook delivery failure rate", "metrics": ["M-15"],
     "promql": "sum(rate(zecpath_webhook_deliveries_total{outcome!=\"delivered\"}[15m])) / "
               "sum(rate(zecpath_webhook_deliveries_total[15m]))", "target": "< 5%"},
]

SLOS = [
    {"id": "SLO-1", "name": "Availability per AI API", "sli": "requests that are not 5xx / all requests",
     "objective": 0.995, "window": "30 d rolling", "budget": "0.5% of requests (~3.6 h of full outage)"},
    {"id": "SLO-2", "name": "Latency", "sli": "sync requests faster than the endpoint SLO / sync requests",
     "objective": 0.95, "window": "30 d rolling", "budget": "5% slow requests"},
    {"id": "SLO-3", "name": "Real-time answers", "sli": "SCR-1 / INT-2 p95 latency", "objective": "<= 300 ms",
     "window": "1 h", "budget": "timeout 800 ms degrades to async scoring"},
    {"id": "SLO-4", "name": "Async freshness", "sli": "jobs started within 2 min (resume) / 15 min (interview)",
     "objective": 0.99, "window": "7 d", "budget": "1% late jobs"},
    {"id": "SLO-5", "name": "Decision quality", "sli": "AI recommendation = human final decision (last 200 reviews)",
     "objective": 0.80, "window": "200 reviews", "budget": "release gate: Day 47 gold >= 30/32"},
    {"id": "SLO-6", "name": "Audit completeness", "sli": "decisions and reviews with a verified audit entry",
     "objective": 1.0, "window": "always", "budget": "none: any gap is a P1"},
]

ROUTING = {
    "P1": {"route": "page primary on-call 24x7 + #inc channel", "ack": "5 min", "examples": "outage, audit, privacy"},
    "P2": {"route": "page on-call (24x7); Slack #ai-ops", "ack": "15 min", "examples": "slow burn, backlog, accuracy"},
    "P3": {"route": "ticket (Jira AIOPS) + Slack, next business day", "ack": "1 business day",
           "examples": "drift, webhook partner failing"},
    "grouping": "group_by [service, severity]; group_wait 30 s, group_interval 5 m, repeat_interval 4 h",
    "inhibition": "AL-01 / AL-04 firing for a service mute AL-07 for that service",
}

ALERT_RULES = [
    {"id": "AL-01", "name": "Availability SLO fast burn", "severity": "P1", "family": "failure", "scope": "per service",
     "service": None, "metrics": ["M-11"], "for_min": 2, "runbook": "RB-01", "owner": "platform on-call",
     "expr": "error_ratio(1h) > 14.4 x 0.5% and error_ratio(5m) > 14.4 x 0.5%",
     "why": "spends 2% of the 30-day error budget in one hour; the 5 m window resets it quickly after recovery"},
    {"id": "AL-02", "name": "Availability SLO slow burn", "severity": "P2", "family": "failure", "scope": "per service",
     "service": None, "metrics": ["M-11"], "for_min": 15, "runbook": "RB-01", "owner": "platform on-call",
     "expr": "error_ratio(6h) > 6 x 0.5% and error_ratio(30m) > 6 x 0.5%", "inhibited_by": ["AL-01", "AL-04"],
     "why": "5% of the budget in 6 hours: a quiet regression that fast-burn misses"},
    {"id": "AL-03", "name": "Latency SLO burn", "severity": "P2", "family": "response_time", "scope": "per service",
     "service": None, "metrics": ["M-01"], "for_min": 5, "runbook": "RB-02", "owner": "platform on-call",
     "expr": "slow_ratio(1h) > 6 x 5% and slow_ratio(5m) > 6 x 5%", "why": "SLO-2 budget burning six times too fast"},
    {"id": "AL-04", "name": "Circuit breaker open", "severity": "P1", "family": "failure", "scope": "per service",
     "service": None, "metrics": ["M-17"], "for_min": 2, "runbook": "RB-03", "owner": "AI service owner",
     "expr": "max_over_time(zecpath_circuit_breaker_state[3m]) == 2", "why": "an AI API is shedding all load"},
    {"id": "AL-05", "name": "Job queue saturation", "severity": "P2", "family": "saturation", "scope": "global",
     "service": "interview", "metrics": ["M-18"], "for_min": 5, "runbook": "RB-04", "owner": "platform on-call",
     "expr": "sum(zecpath_queue_depth{state=~\"queued|retry_scheduled\"}) > 300",
     "why": "60% of QUEUE_LIMIT 500: back-pressure (ZE-305) is near"},
    {"id": "AL-06", "name": "Async freshness: oldest due job", "severity": "P2", "family": "response_time",
     "scope": "global", "service": "interview", "metrics": ["M-19"], "for_min": 10, "runbook": "RB-04",
     "owner": "platform on-call", "expr": "max(zecpath_job_oldest_queued_seconds) > 900",
     "why": "candidates wait for interview results (SLO-4)"},
    {"id": "AL-07", "name": "AI service error ratio", "severity": "P2", "family": "failure", "scope": "per service",
     "service": None, "metrics": ["M-12"], "for_min": 5, "runbook": "RB-03", "owner": "AI service owner",
     "expr": "error_or_fast_fail(10m) / calls(10m) > 10% and same over 2m, calls(10m) >= 50",
     "inhibited_by": ["AL-01", "AL-04"],
     "why": "sharp break of one engine; muted while AL-01 / AL-04 already page for it"},
    {"id": "AL-08", "name": "Score drift (PSI)", "severity": "P3", "family": "accuracy", "scope": "per model",
     "service": "ats_scoring", "metrics": ["M-09"], "for_min": 0, "runbook": "RB-05", "owner": "model owner",
     "expr": "zecpath_score_drift_psi > 0.20 in two consecutive hourly evaluations",
     "why": "input mix or model behaviour changed; check segments before recalibrating"},
    {"id": "AL-09", "name": "AI-human agreement below target", "severity": "P2", "family": "accuracy",
     "scope": "global", "service": "decision", "metrics": ["M-06"], "for_min": 30, "runbook": "RB-06",
     "owner": "model owner + hiring lead", "expr": "agreement(last 200 reviews) < 80%",
     "why": "SLO-5: people overrule the AI more often than the release was validated for"},
    {"id": "AL-10", "name": "Fail-safe Hold surge", "severity": "P2", "family": "failure", "scope": "global",
     "service": "decision", "metrics": ["M-16", "M-22"], "for_min": 10, "runbook": "RB-07", "owner": "AI service owner",
     "expr": "fail_safe(1h) / decisions(1h) > 5% and fail_safe(1h) >= 5",
     "why": "an upstream round keeps failing, so decisions fall back to people"},
    {"id": "AL-11", "name": "Audit gap or verification failure", "severity": "P1", "family": "governance",
     "scope": "global", "service": "audit", "metrics": ["M-24", "M-25", "M-22"], "for_min": 0, "runbook": "RB-08",
     "owner": "security + compliance",
     "expr": "zecpath_audit_verify_ok == 0 or increase(decisions[15m]) > increase(audit decision entries[15m])",
     "why": "SLO-6: every decision must be provable"},
    {"id": "AL-12", "name": "PII or schema violation in logs", "severity": "P1", "family": "governance",
     "scope": "global", "service": "logging", "metrics": ["M-28", "M-29"], "for_min": 0, "runbook": "RB-09",
     "owner": "security + platform", "expr": "increase(zecpath_log_pii_leaks_total[5m]) > 0 or "
                                              "increase(zecpath_log_schema_violations_total[5m]) > 0",
     "why": "personal data must never reach the log store; quarantine and purge"},
    {"id": "AL-13", "name": "Authentication failure burst", "severity": "P2", "family": "security", "scope": "global",
     "service": "gateway", "metrics": ["M-11"], "for_min": 1, "runbook": "RB-10", "owner": "security on-call",
     "expr": "sum(increase(zecpath_http_requests_total{code=~\"ZE-40[12]\"}[5m])) > 30",
     "why": "credential stuffing or a leaked client secret"},
    {"id": "AL-14", "name": "Webhook delivery failing", "severity": "P3", "family": "failure", "scope": "global",
     "service": "webhooks", "metrics": ["M-15"], "for_min": 5, "runbook": "RB-11", "owner": "integrations",
     "expr": "failed(30m) / attempts(30m) > 25% and attempts(30m) >= 5, or any dead letter in 60 m",
     "why": "a partner endpoint is down; events will dead-letter after 2.6 h of retries"},
]
RULE_BY_ID = {r["id"]: r for r in ALERT_RULES}
# keep_firing_for (minutes): an alert stays firing this long after its condition clears, so a noisy signal that
# dips under the threshold for a minute does not resolve and re-page the same incident
KEEP_FIRING = {"AL-01": 5, "AL-02": 15, "AL-04": 5, "AL-08": 60, "AL-09": 30, "AL-13": 5, "AL-14": 30}
for _r in ALERT_RULES:
    _r["keep_firing_min"] = KEEP_FIRING.get(_r["id"], 10)
# which symptom a rule watches: an alert only counts as detecting an incident of the same signal and service
SIGNAL_OF = {"AL-01": "err", "AL-02": "err", "AL-03": "slow", "AL-04": "err", "AL-05": "queue", "AL-06": "queue",
             "AL-07": "err", "AL-08": "drift", "AL-09": "accuracy", "AL-10": "failsafe", "AL-11": "audit",
             "AL-12": "logs", "AL-13": "auth", "AL-14": "webhook", "NV-1": "err", "NV-2": "slow", "NV-3": "queue",
             "NV-4": "drift", "NV-5": "accuracy", "NV-6": "auth", "NV-7": "webhook"}

# What teams usually start with: single-minute thresholds, no windows, no durations, no grouping.
NAIVE_RULES = [
    {"id": "NV-1", "name": "5xx ratio > 1% in any minute", "severity": "P2", "service": None},
    {"id": "NV-2", "name": "p95 latency above the endpoint SLO in any minute", "severity": "P2", "service": None},
    {"id": "NV-3", "name": "queue depth > 20", "severity": "P2", "service": "interview"},
    {"id": "NV-4", "name": "hourly PSI > 0.10", "severity": "P3", "service": "ats_scoring"},
    {"id": "NV-5", "name": "agreement of the last 20 reviews < 80%", "severity": "P2", "service": "decision"},
    {"id": "NV-6", "name": "> 10 authentication failures in a minute", "severity": "P2", "service": "gateway"},
    {"id": "NV-7", "name": "any webhook delivery failure", "severity": "P3", "service": "webhooks"},
]

RUNBOOKS = {
    "RB-01": ["open D3 SLO row; find the service and endpoint with the 5xx spike",
              "follow a trace_id from the error table to the failing span", "roll back the last release if it "
              "started after a deploy; otherwise scale out / fail over the dependency"],
    "RB-02": ["compare p95 per endpoint with the inference panel (engine vs gateway time)",
              "check queue depth and breaker states", "scale the service; open a performance ticket"],
    "RB-03": ["check the breaker timeline and AI error codes", "ZE-306/302: dependency or timeout -> check engine hosts",
              "ZE-301: engine exception -> error group 'where' -> hotfix or disable feature flag"],
    "RB-04": ["check oldest job and depth per kind", "add sandbox / worker replicas (Day 60 autoscaling)",
              "replay dead-lettered jobs with JOB-2 after the fix"],
    "RB-05": ["compare score histograms by requisition and source", "if new requisition mix: annotate, no action",
              "if model behaviour: freeze auto-advance, run the release evaluation, recalibrate"],
    "RB-06": ["open the override table (D5) by requisition and rule", "interview the hiring lead",
              "if a rule is wrong: change policy through review; never edit decisions in place"],
    "RB-07": ["find which round fails (fail_safe stage)", "fix the round; re-run decisions with refresh=true"],
    "RB-08": ["stop decision exports", "run verify() on the WORM copy, find the first bad seq",
              "security incident process; restore from the anchored segment"],
    "RB-09": ["quarantine the stream", "find the emitting event + field", "purge per retention policy, fix redaction"],
    "RB-10": ["identify the client_id / source", "rotate that client's secret, block at the edge",
              "check audit for access during the window"],
    "RB-11": ["contact the partner; check delivery codes", "after recovery, replay dead-lettered events"],
}

ROLLOUT = [
    {"step": 1, "what": "envelope + 5 log streams + redaction in the gateway and worker", "done_when": "100% schema-valid"},
    {"step": 2, "what": "RED metrics, SLO dashboards (D3), fast/slow burn alerts", "done_when": "1 week without a false page"},
    {"step": 3, "what": "tracing with traceparent through jobs and webhooks", "done_when": "every error links a trace"},
    {"step": 4, "what": "decision audit log on WORM + nightly verify", "done_when": "SLO-6 met for 30 days"},
    {"step": 5, "what": "model-quality signals: agreement, drift, gold set (D4)", "done_when": "release gate automated"},
    {"step": 6, "what": "business dashboards D1/D2 with privacy rules", "done_when": "recruiting ops sign-off"},
]


# ---------------------------------------------------------------------------
# 2) Logging structure: streams, envelope, schemas, redaction, sampling
# ---------------------------------------------------------------------------
LEVELS = {"DEBUG": 10, "INFO": 20, "WARN": 30, "ERROR": 40, "CRITICAL": 50}
STREAMS = ("api", "model", "error", "job", "audit")
AI_SERVICES = ["resume_parsing", "ats_scoring", "screening", "interview", "decision"]
LOG_SERVICES = ["gateway"] + AI_SERVICES + ["worker", "webhooks", "audit", "engine"]
LEVEL_POLICY = {
    "DEBUG": "off in production; switched on per trace by an operator flag for 15 min",
    "INFO": "normal requests, model outputs, job results, audit pointers",
    "WARN": "4xx client errors, retries, breaker half-open, consent alternatives",
    "ERROR": "5xx, failed / dead-lettered jobs, breaker open",
    "CRITICAL": "audit verification failure, PII detected in a log stream",
}
LOG_STREAMS = {
    "api": {"what": "one record per API request at the gateway", "events": ["api.request"],
            "sampling": "100% of writes, errors and slow requests; 10% of fast successful reads",
            "retention": "30 d hot + 180 d cold (CERT-In 2022)", "owner": "platform"},
    "model": {"what": "one record per AI inference: engine, model version, input hash, output summary",
              "events": ["model.output"], "sampling": "100%",
              "retention": "365 d, then anonymised (Day 55 RT-06)", "owner": "AI / model owners"},
    "error": {"what": "every error with code, kind, retry action, file:line, fingerprint",
              "events": ["error.request", "error.ai_call", "error.job", "error.breaker"], "sampling": "100%",
              "retention": "180 d", "owner": "service owners"},
    "job": {"what": "async job outcomes and webhook delivery batches", "events": ["job.finished", "job.webhooks"],
            "sampling": "100%", "retention": "30 d hot + 180 d cold", "owner": "platform"},
    "audit": {"what": "pointer to each decision-audit entry (seq, id, hash)",
              "events": ["audit.model.registered", "audit.policy.registered", "audit.decision.recommended",
                         "audit.decision.reviewed"], "sampling": "never sampled",
              "retention": "1095 d WORM (Day 55 RT-08), monthly sealed segments", "owner": "compliance"},
}
ENGINE_NAME = {"parse_resume": "Day 57 ResumeIntake + Days 8-11, 46", "score_ats": "Day 13 ATSScoringEngine",
               "understand": "Day 24 clean_text + Day 25 AnswerUnderstandingEngine",
               "screening_round": "Day 26 screening round via Day 51", "score_answer": "Day 47 TechnicalScorer",
               "interview_rounds": "Day 45 HR, Day 46/47 technical, Day 50 machine test, Day 49 integrity",
               "decide": "Day 51 aggregator + Day 54 FRA-1.1 (Day 57 release)"}
OP_SERVICE = {"parse_resume": "resume_parsing", "score_ats": "ats_scoring", "understand": "screening",
              "screening_round": "screening", "score_answer": "interview", "interview_rounds": "interview",
              "decide": "decision"}
ENGINE_DAYS = {"resume_parsing": (8, 9, 10, 11, 46, 57), "ats_scoring": (13, 51), "screening": (24, 25, 26, 51),
               "interview": (45, 46, 47, 48, 49, 50), "decision": (51, 52, 54, 57)}
ENGINE_STAGES = ("upload", "parse", "ats", "screening", "hr", "technical", "machine_test", "integrity", "decision")
ERROR_ACTIONS = ["returned", "retry", "raise", "fast_fail", "retry_scheduled", "failed", "dead_lettered",
                 "breaker_open", "breaker_half_open", "breaker_closed"]
AUDIT_TYPES = ["model.registered", "policy.registered", "decision.recommended", "decision.reviewed"]
JOB_KINDS = (list(d59.JOB_KINDS) if d59 else ["resume.process", "interview.rounds", "interview.answer"]) + ["webhook.delivery"]

P_TS = r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{3}Z$"
P_CODE = r"^ZE-\d{3}$"
P_APP = r"^APP-[0-9A-F]{10}$"


def _S(**kw):
    return dict(type="string", **kw)


def _N(lo=None, hi=None, null=False, integer=False):
    s = {"type": ["integer" if integer else "number", "null"] if null else ("integer" if integer else "number")}
    if lo is not None:
        s["minimum"] = lo
    if hi is not None:
        s["maximum"] = hi
    return s


def _O(props, req=None, extra=False):
    return {"type": "object", "additionalProperties": extra, "required": list(props) if req is None else list(req),
            "properties": props}


def _A(items, **kw):
    return dict(type="array", items=items, **kw)


def _NULL(s):
    return {"anyOf": [s, {"type": "null"}]}


_SCALAR = {"type": ["string", "number", "boolean", "null"], "maxLength": 80}
_OUT_VALUE = {"anyOf": [_SCALAR, _A({"type": ["string", "number"], "maxLength": 40}, maxItems=24),
                        {"type": "object", "additionalProperties": {"type": "object", "additionalProperties": _SCALAR}}]}
FIELDS = [
    ("schema", "string", "log schema id, versioned with the envelope", LOG_SCHEMA),
    ("seq", "integer", "per-process sequence; gaps show dropped records", 412),
    ("ts", "string", "event time, UTC, ISO-8601 with milliseconds", "2026-10-07T09:00:07.500Z"),
    ("level", "string", "DEBUG | INFO | WARN | ERROR | CRITICAL", "INFO"),
    ("stream", "string", "api | model | error | job | audit", "model"),
    ("event", "string", "dotted event name from a fixed vocabulary", "model.output"),
    ("service", "string", "emitting service", "ats_scoring"),
    ("release", "string", "deployed AI release", RELEASE),
    ("env", "string", "demo | staging | production", "demo"),
    ("trace_id", "string|null", "W3C trace id (32 hex): joins logs, spans and audit entries", "4bf92f35...0e4736"),
    ("span_id", "string|null", "W3C span id (16 hex) of the emitting span", "00f067aa0ba902b7"),
    ("request_id", "string|null", "gateway request id (X-Request-Id header)", "REQ-1A2B3C4D5E"),
    ("application_id", "string|null", "pseudonymous application id; never a name or e-mail", "APP-CA5300EA1C"),
    ("tenant", "string|null", "customer tenant", "zecpath"),
    ("client_id", "string|null", "API client that called", "orchestrator"),
    ("message", "string", "short templated text, <= 240 chars, scrubbed", "POST /v1/ats/scores -> 200"),
    ("attrs", "object", "stream-specific fields, schema per stream", "{...}"),
]
ENVELOPE_PROPS = {
    "schema": {"const": LOG_SCHEMA}, "seq": _N(1, integer=True), "ts": _S(pattern=P_TS),
    "level": _S(enum=list(LEVELS)), "stream": _S(enum=list(STREAMS)), "event": _S(pattern=r"^[a-z]+(\.[a-z_]+)+$"),
    "service": _S(enum=LOG_SERVICES), "release": _S(maxLength=60), "env": _S(enum=["demo", "staging", "production"]),
    "trace_id": _NULL(_S(pattern=r"^[0-9a-f]{32}$")), "span_id": _NULL(_S(pattern=r"^[0-9a-f]{16}$")),
    "request_id": _NULL(_S(pattern=r"^REQ-[0-9A-F]{10}$")), "application_id": _NULL(_S(pattern=P_APP)),
    "tenant": _NULL(_S(maxLength=40)), "client_id": _NULL(_S(maxLength=60)), "message": _S(maxLength=240),
}
STREAM_ATTRS = {
    "api": _O({"method": _S(enum=["GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS"]),
               "route": _S(maxLength=80), "endpoint": _S(maxLength=10), "mode": _S(maxLength=20),
               "status": _N(100, 599, integer=True), "outcome": _S(enum=["success", "client_error", "server_error"]),
               "latency_ms": _N(0), "slo_ms": _N(0, null=True), "slow": {"type": "boolean"},
               "req_bytes": _N(0, integer=True), "error_code": _NULL(_S(pattern=P_CODE)),
               "idempotency": _S(enum=["none", "new", "replayed"]), "retry_after_s": _N(0, null=True),
               "sampled": _S(enum=["write", "error", "slow", "read_sample"])}),
    "model": _O({"service": _S(enum=AI_SERVICES), "operation": _S(enum=list(ENGINE_NAME)), "engine": _S(maxLength=80),
                 "model_version": _S(maxLength=60), "input_sha": _S(pattern=r"^[0-9a-f]{16}$"),
                 "output": {"type": "object", "additionalProperties": _OUT_VALUE},
                 "output_sha": _S(pattern=r"^[0-9a-f]{16}$"), "label": _NULL(_S(maxLength=40)),
                 "confidence": _N(0, 100, null=True), "latency_ms": _N(0)}),
    "error": _O({"code": _S(pattern=P_CODE), "kind": _S(maxLength=20), "http": _N(100, 599, integer=True),
                 "retryable": {"type": "boolean"}, "stage": _NULL(_S(maxLength=40)), "where": _NULL(_S(maxLength=120)),
                 "fingerprint": _S(pattern=r"^[0-9a-f]{12}$"), "attempt": _N(1, integer=True, null=True),
                 "action": _S(enum=ERROR_ACTIONS), "detail": _S(maxLength=240)}),
    "job": _O({"job_id": _S(maxLength=40), "kind": _S(enum=JOB_KINDS),
               "state": _S(enum=["succeeded", "retry_scheduled", "failed", "dead_lettered", "completed"]),
               "attempts": _N(0, integer=True), "queue_wait_s": _N(0, null=True), "run_ms": _N(0, null=True),
               "error_code": _NULL(_S(pattern=P_CODE)), "counts": {"type": "object", "additionalProperties": _N(0)}},
              req=["job_id", "kind", "state", "attempts"]),
    "audit": _O({"audit_seq": _N(1, integer=True), "audit_id": _S(pattern=r"^AUD-[0-9A-F]{10}$"),
                 "type": _S(enum=AUDIT_TYPES), "entry_hash": _S(pattern=r"^[0-9a-f]{64}$"),
                 "decision_id": _NULL(_S(maxLength=40)), "summary": _S(maxLength=120)}),
}
LOG_SCHEMAS = {s: _O(dict(ENVELOPE_PROPS, stream={"const": s}, attrs=STREAM_ATTRS[s]),
                     req=list(ENVELOPE_PROPS) + ["attrs"]) for s in STREAMS}


def validate(obj, schema):
    return d59.check(obj, schema) if d59 else []


DENY_KEYS = {"resume_text", "resume_b64", "resume_bytes", "text", "cleaned_text", "transcript", "answer", "note",
             "name", "email", "phone", "address", "client_secret", "secret", "access_token", "authorization",
             "password", "explanation"}
PII_RULES = [
    ("email", r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"),
    ("phone", r"(?<![\w-])(?:\+91[ -]?)?[6-9]\d{4}[ -]?\d{5}(?![\w-])"),
    ("aadhaar", r"(?<![\w-])\d{4}[ -]\d{4}[ -]\d{4}(?![\w-])"),
    ("pan", r"\b[A-Z]{5}\d{4}[A-Z]\b"),
    ("token", r"(?:Bearer\s+[A-Za-z0-9._-]{8,}|eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9._-]+)"),
    ("secret", r"\b(?:cs|whsec)_[0-9a-f]{16,}\b"),
]
_PII = [(n, re.compile(p)) for n, p in PII_RULES]
MAX_STR = 240


class Redactor:
    """First redaction pass, in the process: drop denied keys, mask PII patterns, cap string length.
    The collector runs pii_scan() as a second, independent check (AL-12)."""

    def __init__(self):
        self.hits = collections.Counter()

    def scrub(self, v):
        if isinstance(v, dict):
            out = {}
            for k, x in v.items():
                if str(k).lower() in DENY_KEYS:
                    self.hits["deny_key"] += 1
                    continue
                out[k] = self.scrub(x)
            return out
        if isinstance(v, (list, tuple)):
            return [self.scrub(x) for x in v]
        if isinstance(v, str):
            for name, rx in _PII:
                v, n = rx.subn(f"[{name}]", v)
                if n:
                    self.hits[name] += n
            return v if len(v) <= MAX_STR else v[:MAX_STR - 3] + "..."
        return v


def pii_scan(text):
    return {n: len(rx.findall(text)) for n, rx in _PII if rx.search(text)}


class Sampler:
    """Head sampling of the api stream only: writes, errors and slow requests are always kept; fast successful
    reads are kept for a fixed share of traces (decided from the trace id, so a trace is kept or dropped whole)."""

    def __init__(self, read_rate=0.10):
        self.read_rate = read_rate

    def decide(self, method, status, slow, trace_id):
        if method != "GET":
            return True, "write"
        if status >= 400:
            return True, "error"
        if slow:
            return True, "slow"
        return (int((trace_id or "0" * 8)[:8], 16) / 0xFFFFFFFF) < self.read_rate, "read_sample"


# ---------------------------------------------------------------------------
# 3) Tracing (W3C trace context) and metrics
# ---------------------------------------------------------------------------
_CUR = contextvars.ContextVar("zecpath61_span", default=None)
NEW_TRACE = object()
SpanCtx = collections.namedtuple("SpanCtx", "trace_id span_id")


class Span:
    __slots__ = ("trace_id", "span_id", "parent_id", "name", "kind", "service", "start_ms", "dur_ms", "status", "attrs",
                 "thread")

    def ctx(self):
        return SpanCtx(self.trace_id, self.span_id)

    def traceparent(self):
        return f"00-{self.trace_id}-{self.span_id}-01"

    def to_dict(self):
        return {k: getattr(self, k) for k in self.__slots__}


def parse_traceparent(v):
    m = re.fullmatch(r"00-([0-9a-f]{32})-([0-9a-f]{16})-0[01]", (v or "").strip())
    return SpanCtx(m.group(1), m.group(2)) if m and m.group(1) != "0" * 32 and m.group(2) != "0" * 16 else None


class Tracer:
    def __init__(self, seed=SEED):
        self.rng = random.Random(seed)
        self.lock = threading.Lock()
        self.spans = []
        self.t0 = time.perf_counter()

    def _hex(self, n):
        with self.lock:
            return f"{self.rng.getrandbits(4 * n):0{n}x}"

    @contextlib.contextmanager
    def span(self, name, kind="internal", service=None, parent=None, **attrs):
        if parent is NEW_TRACE:
            par = None
        elif parent is None:
            cur = _CUR.get()
            par = cur.ctx() if cur is not None else None
        else:
            par = parent.ctx() if isinstance(parent, Span) else parent
        sp = Span()
        sp.trace_id = par.trace_id if par else self._hex(32)
        sp.span_id, sp.parent_id = self._hex(16), par.span_id if par else None
        sp.name, sp.kind, sp.service, sp.status, sp.attrs = name, kind, service, "ok", dict(attrs)
        sp.thread = threading.current_thread().name
        sp.start_ms, sp.dur_ms = (time.perf_counter() - self.t0) * 1000, None
        token = _CUR.set(sp)
        try:
            yield sp
        except BaseException as e:
            sp.status = "error"
            sp.attrs["error"] = getattr(e, "code", type(e).__name__)
            raise
        finally:
            sp.dur_ms = (time.perf_counter() - self.t0) * 1000 - sp.start_ms
            _CUR.reset(token)
            with self.lock:
                self.spans.append(sp)

    def trace(self, trace_id):
        return sorted((s for s in self.spans if s.trace_id == trace_id), key=lambda s: s.start_ms)


class MetricsRegistry:
    """Counters, gauges and fixed-bucket histograms; only catalogue metrics with exactly their labels, a series
    limit per metric (cardinality guard), Prometheus text exposition and histogram_quantile()."""

    def __init__(self, catalogue=None, max_series=MAX_SERIES):
        self.cat = catalogue or METRICS
        self.data, self.series, self.rejected = {}, collections.Counter(), collections.Counter()
        self.max_series = max_series
        self.lock = threading.Lock()

    def _key(self, name, labels):
        spec = self.cat.get(name)
        if spec is None:
            raise KeyError(f"metric {name} is not in the catalogue")
        labels = labels or {}
        if set(labels) != set(spec["labels"]):
            raise ValueError(f"{name}: labels {sorted(labels)} != {spec['labels']}")
        key = (name, tuple((k, str(labels[k])) for k in spec["labels"]))
        if key not in self.data:
            if self.series[name] >= self.max_series:
                self.rejected[name] += 1
                return None
            self.series[name] += 1
            spec_b = spec.get("buckets")
            self.data[key] = {"counts": [0] * (len(spec_b) + 1), "sum": 0.0, "count": 0} if spec["type"] == "histogram" else 0.0
        return key

    def inc(self, name, labels=None, v=1.0):
        with self.lock:
            k = self._key(name, labels)
            if k is not None:
                self.data[k] += v

    def set(self, name, v, labels=None):
        with self.lock:
            k = self._key(name, labels)
            if k is not None:
                self.data[k] = float(v)

    def observe(self, name, value, labels=None):
        with self.lock:
            k = self._key(name, labels)
            if k is None:
                return
            h = self.data[k]
            h["counts"][bisect.bisect_left(self.cat[name]["buckets"], value)] += 1
            h["sum"] += value
            h["count"] += 1

    def _match(self, name, match):
        for (n, lab), v in self.data.items():
            if n == name and all(dict(lab).get(k) == str(x) for k, x in match.items()):
                yield dict(lab), v

    def value(self, name, **match):
        return sum(v for _, v in self._match(name, match))

    def by(self, name, label, **match):
        out = collections.Counter()
        for lab, v in self._match(name, match):
            out[lab[label]] += v if not isinstance(v, dict) else v["count"]
        return dict(out)

    def hist(self, name, **match):
        b = self.cat[name]["buckets"]
        counts, total, n = [0] * (len(b) + 1), 0.0, 0
        for _, h in self._match(name, match):
            counts = [a + c for a, c in zip(counts, h["counts"])]
            total += h["sum"]
            n += h["count"]
        return {"buckets": list(b), "counts": counts, "sum": total, "count": n}

    def quantile(self, name, q, **match):
        """Prometheus histogram_quantile: linear interpolation inside the bucket that holds the rank."""
        h = self.hist(name, **match)
        if not h["count"]:
            return None
        rank, cum, lo = q * h["count"], 0, 0.0
        for bound, c in zip(h["buckets"] + [None], h["counts"]):
            if c and cum + c >= rank:
                if bound is None:
                    return h["buckets"][-1]
                return lo + (bound - lo) * (rank - cum) / c
            cum += c
            lo = bound if bound is not None else lo
        return h["buckets"][-1]

    def render(self, names=None):
        out = []
        for name, spec in self.cat.items():
            if names and name not in names:
                continue
            rows = sorted(((lab, v) for (n, lab), v in self.data.items() if n == name), key=lambda x: x[0])
            if not rows:
                continue
            out += [f"# HELP {name} {spec['help']}", f"# TYPE {name} {spec['type']}"]
            for lab, v in rows:
                ls = ",".join(f'{k}="{x}"' for k, x in lab)
                if spec["type"] == "histogram":
                    cum = 0
                    for bound, c in zip(spec["buckets"] + ["+Inf"], v["counts"]):
                        cum += c
                        out.append(f'{name}_bucket{{{ls}{"," if ls else ""}le="{bound}"}} {cum}')
                    out.append(f"{name}_sum{{{ls}}} {round(v['sum'], 3)}")
                    out.append(f"{name}_count{{{ls}}} {v['count']}")
                else:
                    out.append(f"{name}{{{ls}}} {v:g}" if ls else f"{name} {v:g}")
        return "\n".join(out) + "\n"


# ---------------------------------------------------------------------------
# 4) Decision audit log: hash chain + HMAC + signed checkpoints (WORM anchor)
# ---------------------------------------------------------------------------
CHECKPOINT_EVERY = 8
GENESIS = "0" * 64


def _audit_key(kid):
    """Demo-only HMAC keys, derived so the build is reproducible. Production: KMS / HSM key per month, never
    readable by the service that writes decisions."""
    return hashlib.sha256(f"zecpath-day61-demo-audit|{kid}".encode()).digest()


def merkle_root(hashes):
    level = [bytes.fromhex(h) for h in hashes] or [b""]
    while len(level) > 1:
        if len(level) % 2:
            level.append(level[-1])
        level = [hashlib.sha256(b"\x01" + level[i] + level[i + 1]).digest() for i in range(0, len(level), 2)]
    return hashlib.sha256(b"\x00" + level[0]).hexdigest()


class DecisionAuditLog:
    """Append-only record of every AI recommendation and every human review. Each entry hashes the previous
    entry's hash (chain) and is HMAC-signed; every CHECKPOINT_EVERY entries a Merkle root over the segment is
    signed and anchored in WORM storage, so edits, deletions, reordering and tail truncation are all detectable."""

    def __init__(self, kid="aud-2026-10"):
        self.entries, self.checkpoints = [], []
        self.kid = kid
        self.lock = threading.Lock()

    def append(self, etype, actor, payload, application_id=None, decision_id=None, trace_id=None, at=None):
        with self.lock:
            e = {"seq": len(self.entries) + 1, "audit_id": None, "at": at, "type": etype, "actor": actor,
                 "application_id": application_id, "decision_id": decision_id, "trace_id": trace_id,
                 "payload": payload, "prev_hash": self.entries[-1]["hash"] if self.entries else GENESIS, "kid": self.kid}
            e["audit_id"] = "AUD-" + sha(canon([e["seq"], etype, application_id, decision_id, at]), 10).upper()
            e["hash"] = hashlib.sha256(canon(e).encode()).hexdigest()
            e["sig"] = hmac.new(_audit_key(self.kid), e["hash"].encode(), "sha256").hexdigest()
            self.entries.append(e)
            if len(self.entries) % CHECKPOINT_EVERY == 0:
                self._checkpoint(at)
            return e

    def _checkpoint(self, at=None):
        start = self.checkpoints[-1]["to_seq"] + 1 if self.checkpoints else 1
        seg = self.entries[start - 1:]
        if not seg:
            return None
        cp = {"cp": len(self.checkpoints) + 1, "from_seq": start, "to_seq": seg[-1]["seq"],
              "root": merkle_root([x["hash"] for x in seg]), "at": at, "kid": self.kid}
        cp["sig"] = hmac.new(_audit_key(self.kid), canon(cp).encode(), "sha256").hexdigest()
        self.checkpoints.append(cp)                     # production: written to the WORM bucket + a second region
        return cp

    def seal(self, at=None):
        with self.lock:
            return self._checkpoint(at)

    @staticmethod
    def verify(entries, checkpoints):
        def fail(seq, why):
            return {"ok": False, "entries": len(entries), "first_bad_seq": seq, "reason": why}
        prev = GENESIS
        for i, e in enumerate(entries, 1):
            if e.get("seq") != i:
                return fail(i, "sequence gap or reordering")
            if e.get("prev_hash") != prev:
                return fail(i, "chain broken (prev_hash)")
            body = {k: v for k, v in e.items() if k not in ("hash", "sig")}
            h = hashlib.sha256(canon(body).encode()).hexdigest()
            if h != e.get("hash"):
                return fail(i, "content changed (hash mismatch)")
            if not hmac.compare_digest(hmac.new(_audit_key(e["kid"]), h.encode(), "sha256").hexdigest(), e.get("sig", "")):
                return fail(i, "signature invalid")
            prev = h
        for cp in checkpoints:
            body = {k: v for k, v in cp.items() if k != "sig"}
            if not hmac.compare_digest(hmac.new(_audit_key(cp["kid"]), canon(body).encode(), "sha256").hexdigest(),
                                       cp["sig"]):
                return fail(cp["from_seq"], f"checkpoint {cp['cp']} signature invalid")
            seg = entries[cp["from_seq"] - 1:cp["to_seq"]]
            if len(seg) != cp["to_seq"] - cp["from_seq"] + 1:
                return fail(min(len(entries) + 1, cp["to_seq"]), f"entries missing under checkpoint {cp['cp']}")
            if merkle_root([x["hash"] for x in seg]) != cp["root"]:
                return fail(cp["from_seq"], f"segment differs from anchored checkpoint {cp['cp']}")
        return {"ok": True, "entries": len(entries), "checkpoints": len(checkpoints), "first_bad_seq": None,
                "reason": None}

    def tamper_tests(self):
        """Six attacks on copies of the log; each must be detected and located."""
        base = json.loads(json.dumps(self.entries))
        cps = json.loads(json.dumps(self.checkpoints))
        k = next((e["seq"] for e in base if e["type"] == "decision.recommended"), 1)

        def rechain(es, key_kid, start):
            for e in es[start - 1:]:
                e["prev_hash"] = es[e["seq"] - 2]["hash"] if e["seq"] > 1 else GENESIS
                body = {x: v for x, v in e.items() if x not in ("hash", "sig")}
                e["hash"] = hashlib.sha256(canon(body).encode()).hexdigest()
                e["sig"] = hmac.new(key_kid, e["hash"].encode(), "sha256").hexdigest()
            return es
        cases = []
        es = json.loads(json.dumps(base))
        es[k - 1]["payload"]["category"] = "Selected" if es[k - 1]["payload"].get("category") != "Selected" else "Rejected"
        cases.append(("edit a recommendation in place", es, cps))
        es = json.loads(json.dumps(base))
        del es[k]
        cases.append(("delete one entry", es, cps))
        es = json.loads(json.dumps(base))
        es[k - 1], es[k] = es[k], es[k - 1]
        cases.append(("swap two entries", es, cps))
        es = json.loads(json.dumps(base))
        es[k - 1]["payload"]["rule"] = "R6"
        cases.append(("edit + re-chain without the key", rechain(es, b"attacker-guess", k), cps))
        es = json.loads(json.dumps(base))
        es[k - 1]["payload"]["category"] = "Hold"
        cases.append(("insider with the key edits + re-chains", rechain(es, _audit_key(self.kid), k), cps))
        cases.append(("truncate the tail", json.loads(json.dumps(base))[:-3], cps))
        out = []
        for name, es, c in cases:
            r = self.verify(es, c)
            out.append({"attack": name, "detected": not r["ok"], "first_bad_seq": r["first_bad_seq"], "reason": r["reason"]})
        return out


# ---------------------------------------------------------------------------
# 5) The observability facade used by the gateway
# ---------------------------------------------------------------------------
def model_registry():
    """sha256 of every loaded day file, and a model version per AI service (release + engine file hashes)."""
    files = {}
    layout = _layout()
    for m in list(sys.modules.values()):
        f = getattr(m, "__file__", None) or ""
        legacy = layout.legacy_path(f) if f else None       # a module directly in a day folder, as before
        mm = re.search(r"[\\/]Day (\d+)[\\/][^\\/]+\.py$", "/" + legacy) if legacy else None
        if mm and int(mm.group(1)) <= 60:
            files.setdefault(int(mm.group(1)), f)
    root = find_root()
    days = {}
    for d, f in sorted(files.items()):
        with open(f, "rb") as fh:
            days[d] = {"file": os.path.relpath(f, root).replace("\\", "/"), "sha256_16": sha(fh.read())}
    versions = {s: f"{RELEASE.split()[-1]}+{sha(canon([days.get(d, {}).get('sha256_16') for d in ds]), 10)}"
                for s, ds in ENGINE_DAYS.items()}
    return days, versions


def _flat(v):
    if isinstance(v, bool) or v is None:
        return v
    if isinstance(v, float):
        return round(v, 4) if math.isfinite(v) else None
    if isinstance(v, int):
        return v
    if isinstance(v, (list, tuple)):
        return [x[:40] if isinstance(x, str) else _flat(x) for x in v][:24]
    if isinstance(v, dict):
        return {str(k): _flat(x) for k, x in v.items()}
    return str(v)[:80]


def _num(x):
    return x if isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) else None


def summarise(op, out):
    """Model output -> (summary, label, confidence). Only numbers, labels and counts: never free text."""
    if op == "screening_round":
        out = out[0]
    o = out or {}
    if op == "parse_resume":
        q_ = o.get("quality", {})
        s = {"skills": len(o.get("skills", [])), "jobs": len(o.get("jobs", [])), "total_years": o.get("total_years"),
             "relevant_years": o.get("relevant_years"), "role": o.get("role"), "band": o.get("band"),
             "education": len(o.get("education", [])), "certifications": len(o.get("certifications", [])),
             "failed_checks": list(q_.get("failed_checks", [])), "coverage": q_.get("coverage")}
        lab, conf = o.get("band"), None
    elif op == "score_ats":
        s = {"score": o.get("score"), "normalized": o.get("normalized"), "label": o.get("label"),
             "label_policy": bool(o.get("label_policy")), "matched": len(o.get("matched", [])),
             "required": len(o.get("required", [])), "missing_params": len(o.get("missing_params", [])),
             "confidence": o.get("confidence")}
        lab, conf = o.get("label"), o.get("confidence")
    elif op == "understand":
        s = {"intent": o.get("intent"), "completeness": o.get("completeness"),
             "entities": sorted(map(str, (o.get("entities") or {}).keys())), "flags": len(o.get("flags", [])),
             "topic_score": o.get("topic_score"), "fillers_removed": o.get("fillers_removed")}
        lab, conf = o.get("intent"), None
    elif op == "screening_round":
        s = {"route": o.get("route"), "score": o.get("score"), "normalized": o.get("normalized"),
             "recommendation": o.get("recommendation"), "label": o.get("label"), "answers": o.get("answers"),
             "flags": len(o.get("flags", [])), "stated_years": o.get("stated_years")}
        lab, conf = o.get("label") or o.get("route"), None
    elif op == "score_answer":
        s = {"grade": o.get("grade"), "quality": o.get("quality"), "depth_class": o.get("depth_class"),
             "demonstrated_level": o.get("demonstrated_level"), "gates": len(o.get("gates", [])),
             "misconceptions": o.get("misconceptions")}
        lab, conf = o.get("grade"), None
    elif op == "interview_rounds":
        s = {"rounds": {r["round"]: {"status": r.get("status"), "native": r.get("native"), "normalized": r.get("normalized"),
                                     "label": r.get("label"), "confidence": _num(r.get("confidence"))} for r in (out or [])}}
        lab, conf = None, None
    else:                                               # decide
        s = {k: o.get(k) for k in ("category", "rule", "fit", "fit_band", "decision_score", "confidence", "coverage",
                                   "integrity_level", "stability", "status")}
        s.update(gates=list(o.get("gates", []))[:12], reason_codes=list(o.get("reason_codes", []))[:12])
        lab, conf = o.get("category"), o.get("confidence")
    conf = _num(conf)
    return {k: _flat(v) for k, v in s.items()}, (str(lab)[:40] if lab is not None else None), \
        (conf if conf is None or 0 <= conf <= 100 else None)


class StructuredLogger:
    def __init__(self, obs, release, env="demo", min_level="INFO"):
        self.obs, self.release, self.env, self.min = obs, release, env, LEVELS[min_level]
        self.records, self.violations = [], []
        self.dropped = collections.Counter()
        self.seq = 0
        self.lock = threading.Lock()
        self.redactor = Redactor()
        self.validate_inline = True                     # production: the collector validates; CI validates 100%

    def log(self, stream, event, level, service, message, attrs, application_id=None, request_id=None,
            client_id=None, tenant=None, span=None, keep=True):
        if LEVELS[level] < self.min:
            self.dropped["below_level"] += 1
            return None
        sp = span if span is not None else _CUR.get()
        before = collections.Counter(self.redactor.hits)
        rec = {"schema": LOG_SCHEMA, "seq": 0, "ts": self.obs.now_iso(), "level": level, "stream": stream,
               "event": event, "service": service, "release": self.release, "env": self.env,
               "trace_id": sp.trace_id if sp else None, "span_id": sp.span_id if sp else None,
               "request_id": request_id, "application_id": application_id, "tenant": tenant, "client_id": client_id,
               "message": self.redactor.scrub(message), "attrs": self.redactor.scrub(attrs)}
        for rule, n in (self.redactor.hits - before).items():
            self.obs.metrics.inc("zecpath_log_redactions_total", {"rule": rule}, n)
        with self.lock:
            self.seq += 1
            rec["seq"] = self.seq
        errs = validate(rec, LOG_SCHEMAS[stream]) if self.validate_inline else []
        self.obs.metrics.inc("zecpath_log_records_total", {"stream": stream, "level": level})
        if errs:
            with self.lock:
                self.violations.append({"seq": rec["seq"], "stream": stream, "event": event, "errors": errs[:3]})
            self.obs.metrics.inc("zecpath_log_schema_violations_total", {"stream": stream})
        if not keep:
            self.dropped["sampled_out"] += 1
            return rec
        with self.lock:
            self.records.append(rec)
        return rec


class Observability:
    def __init__(self, clock, release=RELEASE, env="demo", seed=SEED, read_sample=0.10):
        self.clock = clock
        self.metrics = MetricsRegistry()
        self.tracer = Tracer(seed)
        self.logger = StructuredLogger(self, release, env)
        self.sampler = Sampler(read_sample)
        self.audit = DecisionAuditLog()
        self.errors = {}                                # fingerprint -> error group
        self.active = {}                                # application id -> span (engine stages in worker threads)
        self.apps = {}                                  # application id -> (candidate_ref, requisition)
        self.breaker_seen = {}
        self.versions, self.model_days = {}, {}
        self.gw = None
        self.lock = threading.Lock()

    def now_iso(self):
        return self.clock.iso(self.clock.now())

    @staticmethod
    def app_ok(app):
        return app if isinstance(app, str) and re.fullmatch(P_APP, app) else None

    def app_info(self, app):
        if app not in self.apps and self.gw is not None and app:
            row = self.gw.db.get("applications", application_id=app)
            if row:
                self.apps[app] = (row["candidate_ref"], row["requisition"])
        return self.apps.get(app, (None, "unknown"))

    def business(self, app):
        """Business metrics skip synthetic canary applications (candidate_ref CANARY-*)."""
        ref, req = self.app_info(app)
        return (ref is not None and not str(ref).startswith("CANARY-")), req

    # -- api stream -------------------------------------------------------------------------------
    def api_request(self, req, ep, status, env, ms):
        sp = _CUR.get()
        eid = ep["id"] if ep else "none"
        method = ep["method"] if ep else (sp.attrs.get("http.method", "GET") if sp else "GET")
        route = ep["path"] if ep else "unmatched"
        err = env["errors"][0] if env.get("errors") else None
        code = err["code"] if err else None
        slo = ep.get("slo_p95_ms") if ep else None
        slow = bool(slo) and ms > slo
        meta = env.get("meta") or {}
        idem = "replayed" if meta.get("replayed") else ("new" if req is not None and req.headers.get("idempotency-key")
                                                       else "none")
        keep, why = self.sampler.decide(method, status, slow, sp.trace_id if sp else None)
        data = env.get("data") if isinstance(env.get("data"), dict) else {}
        app = self.app_ok((req.params.get("application_id") if req else None) or data.get("application_id"))
        cls = f"{status // 100}xx"
        attrs = {"method": method, "route": route, "endpoint": eid, "mode": ep["mode"] if ep else "none",
                 "status": status, "outcome": "success" if status < 400 else ("client_error" if status < 500 else "server_error"),
                 "latency_ms": round(ms, 3), "slo_ms": slo, "slow": slow,
                 "req_bytes": int(sp.attrs.get("req_bytes", 0)) if sp else 0, "error_code": code,
                 "idempotency": idem, "retry_after_s": _num(err.get("retry_after_s")) if err else None, "sampled": why}
        level = "INFO" if status < 400 else ("WARN" if status < 500 else "ERROR")
        who = {"application_id": app, "request_id": env.get("request_id"), "client_id": req.client if req else None,
               "tenant": req.tenant if req else None}
        self.logger.log("api", "api.request", level, ep["service"] if ep else "gateway",
                        f"{method} {route} -> {status}" + (f" {code}" if code else ""), attrs, keep=keep, **who)
        self.metrics.inc("zecpath_http_requests_total", {"endpoint": eid, "status_class": cls, "code": code or "none"})
        self.metrics.observe("zecpath_http_request_duration_ms", ms, {"endpoint": eid, "method": method,
                                                                     "status_class": cls})
        if err:
            where = None
            if code == "ZE-500" and self.gw is not None and self.gw.S.incidents.items:
                where = self.gw.S.incidents.items[-1].get("where")
            self.error("error.request", ep["service"] if ep else "gateway", code, err["kind"], status, err["retryable"],
                       err.get("detail") or err.get("title") or "", stage=ep["service"] if ep else "api", where=where,
                       action="returned", **who)
        if eid == "RP-1" and status == 202 and idem != "replayed" and app:
            biz, rq = self.business(app)
            if biz:
                self.metrics.inc("zecpath_pipeline_events_total", {"type": "application.received", "requisition": rq})

    # -- error stream -----------------------------------------------------------------------------
    def error(self, event, service, code, kind, http, retryable, detail, stage=None, where=None, attempt=None,
              action="returned", level=None, application_id=None, request_id=None, client_id=None, tenant=None,
              span=None):
        fp = sha(f"{code}|{service}|{stage}|{where}", 12)
        ts = self.now_iso()
        sp = span if span is not None else _CUR.get()
        with self.lock:
            g = self.errors.get(fp)
            if g is None:
                g = self.errors[fp] = {"fingerprint": fp, "code": code, "kind": kind, "http": http, "service": service,
                                       "stage": stage, "where": where, "count": 0, "first_seen": ts, "last_seen": ts,
                                       "actions": collections.Counter(), "example_trace": None}
            g["count"] += 1
            g["last_seen"] = ts
            g["actions"][action] += 1
            if g["example_trace"] is None and sp is not None:
                g["example_trace"] = sp.trace_id
        lvl = level or ("ERROR" if http >= 500 or action in ("failed", "dead_lettered") else "WARN")
        attrs = {"code": code, "kind": kind, "http": int(http), "retryable": bool(retryable), "stage": stage,
                 "where": where, "fingerprint": fp, "attempt": attempt, "action": action, "detail": str(detail)}
        self.logger.log("error", event, lvl, service if service in LOG_SERVICES else "gateway",
                        f"{code} ({kind}) at {stage or service}: {action}", attrs, application_id=self.app_ok(application_id),
                        request_id=request_id, client_id=client_id, tenant=tenant, span=sp)

    def error_z(self, event, service, err, **kw):
        self.error(event, service, err.code, err.kind, err.http, err.retryable, err.message, stage=err.stage or service, **kw)

    def ai_attempt(self, service, outcome):
        self.metrics.inc("zecpath_ai_calls_total", {"service": service, "outcome": outcome})

    def breaker(self, service, br):
        state = br.state
        self.metrics.set("zecpath_circuit_breaker_state", {"closed": 0, "half_open": 1, "open": 2}[state], {"service": service})
        old = self.breaker_seen.get(service, "closed")
        if state != old:
            self.breaker_seen[service] = state
            self.error("error.breaker", service, "ZE-304", "dependency", 503, True, f"{service} breaker {old} -> {state}",
                       stage=f"{service}.breaker", action=f"breaker_{state}", level="ERROR" if state == "open" else "INFO")

    # -- model stream -----------------------------------------------------------------------------
    def infer(self, op, app_id, inputs, fn):
        service = OP_SERVICE[op]
        with self.tracer.span(f"model.{op}", service=service) as sp:
            prev = self.active.get(app_id) if app_id else None
            if app_id:
                self.active[app_id] = sp
            t0 = time.perf_counter()
            try:
                out = fn()
            finally:
                if app_id:
                    if prev is None:
                        self.active.pop(app_id, None)
                    else:
                        self.active[app_id] = prev
            self.model_output(op, service, app_id, sha(canon(inputs)), out, (time.perf_counter() - t0) * 1000)
        return out

    def model_output(self, op, service, app_id, input_sha, out, ms):
        s, label, conf = summarise(op, out)
        attrs = {"service": service, "operation": op, "engine": ENGINE_NAME[op],
                 "model_version": self.versions.get(service, RELEASE), "input_sha": input_sha, "output": s,
                 "output_sha": sha(canon(s)), "label": label, "confidence": conf, "latency_ms": round(ms, 3)}
        app = self.app_ok(app_id)
        self.logger.log("model", "model.output", "INFO", service, f"{op} -> {label if label is not None else 'ok'}",
                        attrs, application_id=app)
        self.metrics.observe("zecpath_ai_inference_duration_ms", ms, {"service": service, "operation": op})
        if not app:
            return
        biz, rq = self.business(app)
        if not biz:
            return

        def outcome(rnd, lab):
            self.metrics.inc("zecpath_round_outcomes_total", {"round": rnd, "label": lab or "none", "requisition": rq})
        if op == "score_ats":
            outcome("ats", label)
        elif op == "screening_round":
            outcome("screening", s.get("label") or s.get("route"))
            self.metrics.inc("zecpath_consent_routes_total", {"stage": "screening", "route": s.get("route") or "ai"})
        elif op == "interview_rounds":
            for rnd, v in s["rounds"].items():
                outcome(rnd, v.get("label") or v.get("status"))
        elif op == "decide":
            self.metrics.inc("zecpath_decisions_total", {"category": s.get("category"), "rule": s.get("rule")})
            if conf is not None:
                self.metrics.observe("zecpath_decision_confidence", conf, {"category": s.get("category")})

    def stage_wrapper(self, app_id, name, fn):
        tracer, active = self.tracer, self.active

        def run(*x, **k):
            parent = _CUR.get() or active.get(app_id)
            with tracer.span(f"engine.{name}", service="engine", parent=parent if parent is not None else NEW_TRACE,
                             stage=name) as sp:
                rec = fn(*x, **k)
                st = getattr(rec, "status", None)
                if isinstance(st, str):
                    sp.attrs["status"] = st
                return rec
        run.__wrapped__ = fn
        return run

    # -- job stream -------------------------------------------------------------------------------
    def job(self, job, state, wait_s, run_ms, err, span):
        level = {"succeeded": "INFO", "retry_scheduled": "WARN"}.get(state, "ERROR")
        attrs = {"job_id": job["job_id"], "kind": job["kind"], "state": state, "attempts": int(job["attempts"]),
                 "queue_wait_s": round(wait_s, 3), "run_ms": round(run_ms, 3), "error_code": err.get("code") if err else None}
        app = self.app_ok(job.get("application_id"))
        self.logger.log("job", "job.finished", level, "worker", f"{job['kind']} attempt {job['attempts']}: {state}",
                        attrs, application_id=app, client_id=job.get("client_id"), span=span)
        self.metrics.inc("zecpath_jobs_total", {"kind": job["kind"], "outcome": state})
        self.metrics.observe("zecpath_job_run_duration_ms", run_ms, {"kind": job["kind"]})
        self.metrics.observe("zecpath_job_queue_wait_seconds", wait_s, {"kind": job["kind"]})
        if err:
            self.error("error.job", "worker", err.get("code", "ZE-500"), err.get("kind", "internal"), int(err.get("status", 500)),
                       bool(err.get("retryable")), err.get("detail") or "", stage=job["kind"], attempt=int(job["attempts"]),
                       action=state, application_id=app, span=span)

    def queue_gauges(self, gw):
        now = gw.clock.now()
        with gw.db.lock:
            counts = dict(gw.db.cx.execute("SELECT status, COUNT(*) FROM jobs GROUP BY status").fetchall())
            oldest = dict(gw.db.cx.execute("SELECT kind, MIN(run_at) FROM jobs WHERE status IN ('queued','retry_scheduled') "
                                           "AND run_at <= ? GROUP BY kind", (now,)).fetchall())
        for st in d59.JOB_STATES:
            self.metrics.set("zecpath_queue_depth", counts.get(st, 0), {"state": st})
        for kind in JOB_KINDS[:-1]:
            self.metrics.set("zecpath_job_oldest_queued_seconds", max(0.0, now - oldest[kind]) if oldest.get(kind) else 0,
                             {"kind": kind})

    def webhooks(self, stats, span, n):
        for k, v in stats.items():
            self.metrics.inc("zecpath_webhook_deliveries_total", {"outcome": k}, v)
        if stats:
            level = "ERROR" if stats.get("dead_lettered") else ("WARN" if stats.get("retry_scheduled") else "INFO")
            self.logger.log("job", "job.webhooks", level, "webhooks", f"webhook batch {n}: {dict(stats)}",
                            {"job_id": f"DLV-BATCH-{n:04d}", "kind": "webhook.delivery", "state": "completed",
                             "attempts": int(sum(stats.values())), "counts": {k: int(v) for k, v in stats.items()}},
                            span=span)

    def domain_event(self, etype, app):
        if app and self.app_ok(app):
            biz, rq = self.business(app)
            if biz:
                self.metrics.inc("zecpath_pipeline_events_total", {"type": etype, "requisition": rq})

    # -- audit stream -----------------------------------------------------------------------------
    def _audit_ptr(self, e, summary):
        self.metrics.inc("zecpath_audit_entries_total", {"type": e["type"]})
        self.logger.log("audit", "audit." + e["type"], "INFO", "audit", f"{e['type']} {e['audit_id']}",
                        {"audit_seq": e["seq"], "audit_id": e["audit_id"], "type": e["type"], "entry_hash": e["hash"],
                         "decision_id": e["decision_id"], "summary": summary[:120]},
                        application_id=self.app_ok(e["application_id"]))

    def register_models(self, days, versions):
        self.model_days, self.versions = days, versions
        for svc in AI_SERVICES:
            e = self.audit.append("model.registered", {"kind": "service", "id": "release-manager"},
                                  {"service": svc, "model_version": versions[svc], "days": list(ENGINE_DAYS[svc]),
                                   "files": {str(d): days[d]["sha256_16"] for d in ENGINE_DAYS[svc] if d in days}},
                                  at=self.now_iso())
            self._audit_ptr(e, f"{svc} {versions[svc]}")
        e = self.audit.append("policy.registered", {"kind": "service", "id": "release-manager"},
                              {"policy": "FRA-1.1 (Day 54) via Day 57 stable release", "release": RELEASE,
                               "human_in_the_loop": "every recommendation waits for a person (DEC-3)"}, at=self.now_iso())
        self._audit_ptr(e, "FRA-1.1")

    def audit_decision(self, gw, req, data):
        app = data["application_id"]
        a = gw.ai.ctx.get(app)
        rec = a.recs.get("decision") if a is not None else None
        if rec is not None and getattr(rec, "status", None) == "fail_safe":
            self.metrics.inc("zecpath_fail_safe_decisions_total", {"stage": "decision"})
        payload = {k: data.get(k) for k in ("category", "rule", "fit", "fit_band", "decision_score", "confidence",
                                            "integrity_level", "stability", "policy", "status")}
        payload.update(gates=list(data.get("gates", [])), reason_codes=list(data.get("reason_codes", [])),
                       rounds=dict(data.get("rounds") or {}), model_versions=dict(self.versions),
                       input_sha=sha(canon({"rounds": data.get("rounds"), "gates": data.get("gates")})),
                       explanation_sha=sha(canon(data.get("explanation", []))))
        sp = _CUR.get()
        e = self.audit.append("decision.recommended", {"kind": "service", "id": "decision-ai", "client": req.client},
                              payload, app, data["decision_id"], sp.trace_id if sp else None, self.now_iso())
        self._audit_ptr(e, f"{data['category']} by {data['rule']}")

    def audit_review(self, req, body, data):
        note = body.get("note") or ""
        ref = "USR-" + sha(f"{req.client}|{body['reviewer']}", 10).upper()
        agree = data["ai_category"] == data["final_category"]
        payload = {"ai_category": data["ai_category"], "final_category": data["final_category"], "action": data["action"],
                   "agree": agree, "reviewer_ref": ref, "role": "hiring_manager" if "manager" in body["reviewer"] else "recruiter",
                   "note_sha": sha(note) if note else None, "note_chars": len(note)}
        sp = _CUR.get()
        e = self.audit.append("decision.reviewed", {"kind": "human", "id": ref, "client": req.client}, payload,
                              data["application_id"], data["decision_id"], sp.trace_id if sp else None, self.now_iso())
        self._audit_ptr(e, f"{data['action']}: {data['ai_category']} -> {data['final_category']}")
        self.metrics.inc("zecpath_decision_reviews_total", {"agreement": "agree" if agree else "override",
                                                           "ai_category": data["ai_category"],
                                                           "final_category": data["final_category"]})

    def lineage(self, app):
        """Everything needed to explain one decision: audit entries, model outputs, errors, traces."""
        entries = [e for e in self.audit.entries if e["application_id"] == app]
        recs = [r for r in self.logger.records if r["application_id"] == app]
        models = [{"ts": r["ts"], "operation": r["attrs"]["operation"], "label": r["attrs"]["label"],
                   "confidence": r["attrs"]["confidence"], "model_version": r["attrs"]["model_version"],
                   "input_sha": r["attrs"]["input_sha"], "trace_id": r["trace_id"]}
                  for r in recs if r["stream"] == "model"]
        errors = [{"ts": r["ts"], "event": r["event"], "code": r["attrs"]["code"], "action": r["attrs"]["action"],
                   "trace_id": r["trace_id"]} for r in recs if r["stream"] == "error"]
        dec = next((e for e in entries if e["type"] == "decision.recommended"), None)
        rev = next((e for e in entries if e["type"] == "decision.reviewed"), None)
        return {"application_id": app, "candidate_ref": self.apps.get(app, (None,))[0],
                "recommendation": {k: dec["payload"].get(k) for k in ("category", "rule", "fit", "confidence", "gates",
                                                                      "reason_codes", "rounds", "integrity_level")} if dec else None,
                "recommendation_audit": {"seq": dec["seq"], "audit_id": dec["audit_id"], "trace_id": dec["trace_id"]} if dec else None,
                "review": dict(rev["payload"], seq=rev["seq"], audit_id=rev["audit_id"]) if rev else None,
                "model_outputs": models, "errors": errors,
                "traces": sorted({r["trace_id"] for r in recs if r["trace_id"]}),
                "chain_verified": DecisionAuditLog.verify(self.audit.entries, self.audit.checkpoints)["ok"]}


# ---------------------------------------------------------------------------
# 6) Instrumented gateway (Day 60 OptimizedGateway subclass)
# ---------------------------------------------------------------------------
_AI60 = d60.OptimizedAIServices if d60 else object
_GW60 = d60.OptimizedGateway if d60 else object


class ObservedAIServices(_AI60):
    """Each AI operation becomes a model.<op> span + one model-output record; engine stages get engine.* spans."""

    def open(self, app_id, candidate):
        a = super().open(app_id, candidate)
        obs = self.gw.obs
        for name in ENGINE_STAGES:
            fn = getattr(a.J, name, None)
            if callable(fn):
                setattr(a.J, name, obs.stage_wrapper(app_id, name, fn))
        return a

    def parse_resume(self, a, raw):
        f = super().parse_resume
        return self.gw.obs.infer("parse_resume", a.app_id, {"resume_sha": sha(raw)}, lambda: f(a, raw))

    def score_ats(self, a):
        f = super().score_ats
        parse = a.recs.get("parse")
        return self.gw.obs.infer("score_ats", a.app_id, {"parse": sha(canon(parse.out)) if parse else None,
                                                         "requisition": a.ctx["c"].get("requisition")}, lambda: f(a))

    def understand(self, a, body):
        f = super().understand
        return self.gw.obs.infer("understand", a.app_id, {"q": body.get("question_id"), "text": sha(body.get("text", ""))},
                                 lambda: f(a, body))

    def screening_round(self, a, answers, scorecard):
        f = super().screening_round
        return self.gw.obs.infer("screening_round", a.app_id, {"answers": sha(canon(answers)), "scorecard": bool(scorecard)},
                                 lambda: f(a, answers, scorecard))

    def score_answer(self, body):
        f = super().score_answer
        return self.gw.obs.infer("score_answer", None, {k: body.get(k) for k in ("question_id", "stage", "skill")} |
                                 {"text": sha(body.get("text", ""))}, lambda: f(body))

    def interview_rounds(self, a, rounds, recording_ref):
        f = super().interview_rounds
        return self.gw.obs.infer("interview_rounds", a.app_id, {"rounds": list(rounds), "recording": recording_ref},
                                 lambda: f(a, rounds, recording_ref))

    def decide(self, a):
        f = super().decide
        rounds = {k: [_num(getattr(v, "nrs", None)), _num(getattr(v, "native", None)), _num(getattr(v, "confidence", None))]
                  for k, v in (a.ctx.get("rounds") or {}).items()}
        return self.gw.obs.infer("decide", a.app_id, {"rounds": rounds}, lambda: f(a))


class ObservedGateway(_GW60):
    """Day 60 gateway + telemetry. Same endpoints, envelopes and decisions. call_ai repeats Day 59's resilience
    loop step by step and reports every attempt, retry, fast-fail and breaker transition."""

    def __init__(self, system=None, obs=None, **kw):
        super().__init__(system, **kw)
        self.ai = ObservedAIServices(self, self.ai.overlap)
        self.obs = obs or Observability(self.clock)
        self.obs.gw = self
        days, versions = model_registry()
        self.obs.register_models(days, versions)
        self.job_ctx = {}
        self.deliveries = 0

    def handle(self, method, path, body=None, headers=None, raw_len=None):
        tp = next((parse_traceparent(v) for k, v in (headers or {}).items() if k.lower() == "traceparent"), None)
        try:
            size = raw_len if raw_len is not None else (len(canon(body).encode()) if body is not None else 0)
        except ValueError:
            size = 0
        with self.obs.tracer.span("http.request", kind="server", service="gateway", parent=tp or NEW_TRACE) as sp:
            sp.attrs.update({"http.method": method, "req_bytes": size})
            st, hd, env = super().handle(method, path, body, headers, raw_len)
            if st >= 500:
                sp.status = "error"
        return st, dict(hd, traceparent=sp.traceparent()), env

    def _done(self, req, ep, status, env, headers, t0):
        out = super()._done(req, ep, status, env, headers, t0)
        eid = ep["id"] if ep else "none"
        ms = self.latency[eid][-1] if self.latency.get(eid) else (time.perf_counter() - t0) * 1000
        sp = _CUR.get()
        if sp is not None:
            sp.name = f"{ep['method']} {ep['path']}" if ep else "http.unmatched"
            sp.attrs.update(endpoint=eid, status=status)
        self.obs.api_request(req, ep, status, env, ms)
        return out

    def call_ai(self, service, key, fn, attempts=None, timeout_s="policy"):
        pol = d59.RESILIENCE[service]
        limit = pol["timeout_s"] if timeout_s == "policy" else timeout_s
        br = self.breakers[service]
        n = attempts or pol["attempts"]
        obs = self.obs
        app = obs.app_ok(key)
        for attempt in range(1, n + 1):
            if not br.allow(self.clock.now()):
                self.calls[(service, "fast_fail")] += 1
                obs.ai_attempt(service, "fast_fail")
                obs.breaker(service, br)
                err = ZError("ZE-304", f"{service} circuit open", service)
                obs.error_z("error.ai_call", service, err, attempt=attempt, action="fast_fail", application_id=app)
                raise err
            try:
                with obs.tracer.span(f"ai.{service}", kind="client", service=service, attempt=attempt):
                    self.faults.before(service, key)
                    t0 = time.perf_counter()
                    with self.engine_lock:
                        out = fn()
                    if limit is not None and time.perf_counter() - t0 > limit:
                        raise ZError("ZE-302", f"{service} exceeded {limit} s", service)
                br.record(True, self.clock.now())
                outcome = "ok" if attempt == 1 else "ok_after_retry"
                self.calls[(service, outcome)] += 1
                obs.ai_attempt(service, outcome)
                obs.breaker(service, br)
                return out
            except Exception as e:
                err = d57.classify_exception(e, service)
                if err.kind in d59.BREAKER_KINDS:
                    br.record(False, self.clock.now())
                self.calls[(service, err.code)] += 1
                last = not err.retryable or attempt == n
                obs.ai_attempt(service, "error")
                obs.metrics.inc("zecpath_ai_errors_total", {"service": service, "code": err.code})
                obs.error_z("error.ai_call", service, err, attempt=attempt, action="raise" if last else "retry",
                            where=d57._where(e), application_id=app)
                obs.breaker(service, br)
                if last:
                    raise err from None
                self.clock.advance(d59.backoff(attempt, pol["base_s"], pol["cap_s"], self.rng))

    def enqueue(self, kind, app_id, client, payload):
        job = super().enqueue(kind, app_id, client, payload)
        sp = _CUR.get()
        if sp is not None:
            self.job_ctx[job["job_id"]] = sp.ctx()      # production: traceparent stored in the job payload
        return job

    def run_job(self, job):
        parent = self.job_ctx.get(job["job_id"]) or NEW_TRACE
        wait_s = max(0.0, self.clock.now() - (job.get("run_at") or self.clock.now()))
        t0 = time.perf_counter()
        with self.obs.tracer.span(f"job {job['kind']}", kind="consumer", service="worker", parent=parent,
                                  job_id=job["job_id"], attempt=job["attempts"]) as sp:
            state = super().run_job(job)
            if state != "succeeded":
                sp.status = "error"
        row = self.db.get("jobs", job_id=job["job_id"]) or {}
        err = (row.get("last_error") or None) if state != "succeeded" else None
        self.obs.job(job, state, wait_s, (time.perf_counter() - t0) * 1000, err, sp)
        self.obs.queue_gauges(self)
        return state

    def deliver(self, max_rounds=50):
        self.deliveries += 1
        with self.obs.tracer.span("webhooks.deliver", kind="producer", service="webhooks", parent=NEW_TRACE) as sp:
            stats = super().deliver(max_rounds)
        self.obs.webhooks(stats, sp, self.deliveries)
        return stats

    def emit(self, etype, app_id, data):
        eid = super().emit(etype, app_id, data)
        self.obs.domain_event(etype, app_id)
        return eid

    def h_decide(self, req, body):
        status, data, warnings = super().h_decide(req, body)
        if status == 201:
            self.obs.audit_decision(self, req, data)
        return status, data, warnings

    def h_review_decision(self, req, body):
        status, data, warnings = super().h_review_decision(req, body)
        self.obs.audit_review(req, body, data)
        return status, data, warnings


# ---------------------------------------------------------------------------
# 7) Instrumented run: cohort + canary + error probes + panel reviews
# ---------------------------------------------------------------------------
PROBES = [
    ("P-01", "no access token", None, "GET", "/v1/resumes/{app}", None, None, "ZE-401"),
    ("P-02", "tampered access token", "bad-token", "GET", "/v1/resumes/{app}", None, None, "ZE-401"),
    ("P-03", "scope not granted (portal asks for a decision)", "candidate-portal", "POST", "/v1/decisions",
     {"application_id": "{app}"}, None, "ZE-403"),
    ("P-04", "request body fails the schema", "orchestrator", "POST", "/v1/ats/scores", {"application": "{app}"}, None,
     "ZE-107"),
    ("P-05", "unknown route", "orchestrator", "GET", "/v1/candidates", None, None, "ZE-109"),
    ("P-06", "method not allowed", "orchestrator", "DELETE", "/v1/decisions/{app}", None, None, "ZE-110"),
    ("P-07", "idempotency key reused with another body", "candidate-portal", "POST", "/v1/resumes", "variant",
     "resume-E01-REQ-T01", "ZE-108"),
    ("P-08", "another tenant's application", "acme-ats-connector", "GET", "/v1/resumes/{app}", None, None, "ZE-109"),
    ("P-09", "second review of a final decision", "recruiter-console", "POST", "/v1/decisions/{app}/review",
     {"action": "confirm", "reviewer": "hiring manager (panel)"}, "review-again-{app}", "ZE-112"),
]


def _fill(o, app):
    if isinstance(o, str):
        return o.replace("{app}", app)
    if isinstance(o, dict):
        return {k: _fill(v, app) for k, v in o.items()}
    return o


def run_probes(gw, app, ids):
    out, clients = [], {}
    for pid, what, client, method, path, body, key, expect in PROBES:
        if pid not in ids:
            continue
        gw.clock.advance(0.5)
        if body == "variant":
            c = d56.COHORT_BY_ID["E01"]
            body = {"candidate_ref": "E01", "requisition_id": c["requisition"], "file_name": "E01_resume_v2.txt",
                    "resume_text": c["resume"] + "\n", "consent": {"P1": True, "P2": True, "P3": True, "P4": True}}
        body, key, url = _fill(body, app), _fill(key, app), _fill(path, app)
        if client in (None, "bad-token"):
            h = {} if client is None else {"Authorization": "Bearer eyJhbGciOiJub25lIn0.e30.x"}
            st, hd, env = gw.handle(method, url, body, h)
        else:
            if client not in clients:
                clients[client] = d59.Client(gw, client).login()
            st, hd, env = clients[client].call(method, url, body, key=key)
        code = env["errors"][0]["code"] if env["errors"] else None
        out.append({"probe": pid, "what": what, "status": st, "code": code, "expected": expect,
                    "ok": code == expect and st == d59.ERRORS[expect]["http"], "trace_id": hd["traceparent"][3:35]})
    return out


def canary(gw):
    """Synthetic canary application (excluded from business metrics) used to exercise an ATS outage end to end:
    retries -> breaker opens -> fast-fail with Retry-After -> half-open probe -> closed."""
    portal, orch = d59.Client(gw, "candidate-portal").login(), d59.Client(gw, "orchestrator").login()
    c = d56.COHORT_BY_ID["E01"]
    gw.clock.advance(1.0)
    st, _, env = portal.call("POST", "/v1/resumes", {"candidate_ref": "CANARY-01", "requisition_id": c["requisition"],
                                                     "file_name": "canary_resume.txt", "resume_text": c["resume"],
                                                     "consent": {"P1": True, "P2": True, "P3": True, "P4": True}},
                             key="canary-CANARY-01-0001")
    app = env["data"]["application_id"]
    gw.drain(deliver=False)
    t_out = gw.clock.now()
    gw.faults.outages["ats_scoring"] = (t_out, t_out + 20.0)
    steps = []
    for i in range(5):
        if i == 4:
            gw.clock.advance(35.0)                      # outage over, breaker open window (30 s) elapsed
        else:
            gw.clock.advance(0.5)
        st, hd, env = orch.call("POST", "/v1/ats/scores", {"application_id": app})
        steps.append({"call": i + 1, "t_s": round(gw.clock.now() - t_out, 2), "status": st,
                      "code": env["errors"][0]["code"] if env["errors"] else None, "retry_after": hd.get("Retry-After"),
                      "breaker": gw.breakers["ats_scoring"].state})
    gw.faults.outages.pop("ats_scoring", None)
    return {"application_id": app, "steps": steps,
            "transitions": [t for t in gw.breakers["ats_scoring"].transitions]}


def panel_reviews(gw, cohort, rows):
    """The reviewer panel (Day 56 HUMAN labels) confirms or overrides each AI recommendation through DEC-3."""
    rec = d59.Client(gw, "recruiter-console").login()
    out = {}
    for c in cohort:
        dec = rows[c["id"]].get("decision") or {}
        if "category" not in dec:
            continue
        panel = c["human"]["final"]
        body = {"action": "confirm", "reviewer": "hiring manager (panel)"}
        if panel != dec["category"]:
            body = {"action": "override", "final_category": panel, "reviewer": "hiring manager (panel)",
                    "note": f"panel consensus differs from the AI recommendation ({dec['category']} -> {panel})"}
        gw.clock.advance(0.5)
        app = rows[c["id"]]["application_id"]
        st, _, env = rec.call("POST", f"/v1/decisions/{app}/review", body, key=f"review-{app}")
        out[c["id"]] = {"status": st, "ai": dec["category"], "rule": dec.get("rule"), "panel": panel,
                        "action": body["action"], "final": env["data"]["final_category"] if st == 200 else None}
    return out


def make_system():
    S = d57.StableSystem()
    patches = d60.PerfPatches(S.P).install(("OPT-01", "OPT-02", "OPT-03", "OPT-04"))
    return S, patches, d60.warm_up(S)


def run_observed(gw, cohort=None):
    cohort = cohort or d56.COHORT
    run = d59.run_cohort(gw, cohort, faults=True, review=False)
    rows = run["rows"]
    can = canary(gw)
    first = rows[cohort[0]["id"]]["application_id"]
    probes = run_probes(gw, first, {p[0] for p in PROBES[:-1]})
    reviews = panel_reviews(gw, cohort, rows)
    probes += run_probes(gw, first, {"P-09"})
    tp = "00-" + "ab" * 16 + "-" + "cd" * 8 + "-01"    # a client that already started a trace
    st, hd, env = gw.handle("GET", "/v1/health", None, {"traceparent": tp})
    gw.deliver()
    gw.obs.audit.seal(gw.obs.now_iso())
    gw.obs.metrics.set("zecpath_audit_verify_ok", 1 if DecisionAuditLog.verify(gw.obs.audit.entries,
                                                                                gw.obs.audit.checkpoints)["ok"] else 0)
    return {"rows": rows, "run": run, "canary": can, "probes": probes, "reviews": reviews,
            "propagation": {"sent": tp, "returned": hd.get("traceparent"), "status": st}}


def gold_eval(gw):
    P = gw.S.P
    gold = P.d47.GOLD
    grades = [P.scorer47.score(g[4], P.scorer47.item_for(g[1], stage=g[2], skill=g[3])).grade for g in gold]
    agree = sum(a == g[5] for a, g in zip(grades, gold))
    gw.obs.metrics.set("zecpath_gold_eval_agreement_ratio", agree / len(gold), {"suite": "day47_gold"})
    return {"suite": "Day 47 gold set", "answers": len(gold), "agree": agree,
            "misses": [g[0] for a, g in zip(grades, gold) if a != g[5]]}


def sensitive_tokens(cohort):
    toks = set()
    for c in cohort:
        txt = c.get("resume", "")
        m = re.search(r"Name:\s*(.+)", txt)
        if m:
            toks.add(m.group(1).strip())
        toks.update(re.findall(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", txt))
        toks.update(x.strip() for x in re.findall(r"\+?\d[\d -]{8,}\d", txt) if sum(ch.isdigit() for ch in x) >= 10)
        for v in (c.get("screening") or {}).values():
            if isinstance(v, str) and len(v) >= 20:
                toks.add(v[:40])
    return sorted(t for t in toks if len(t) >= 6)


def overhead_benchmark(n=3000):
    """Cost of the telemetry added to one request (span + api record + metrics) and to one model output."""
    obs = Observability(d59.SimClock())
    ep = d59.EP_BY_ID["ATS-1"]
    req = d59.Req("REQ-0000000001", ep, "orchestrator", "zecpath", ["ats:write"], {}, {})
    env = {"request_id": "REQ-0000000001", "errors": [], "meta": {"replayed": False},
           "data": {"application_id": "APP-0000000001"}}
    out = {"score": 81.2, "normalized": 74.0, "label": "advance", "label_policy": None, "matched": ["a"] * 6,
           "required": ["a"] * 6, "missing_params": [], "confidence": 92.0}
    res = {}
    for inline in (True, False):
        obs.logger.validate_inline = inline
        for name, fn in (("api_request", lambda: obs.api_request(req, ep, 200, env, 3.2)),
                         ("model_output", lambda: obs.model_output("score_ats", "ats_scoring", "APP-0000000001",
                                                                   "0" * 16, out, 2.1))):
            samples = []
            for _ in range(5):
                obs.logger.records.clear()
                t = time.perf_counter()
                for _ in range(n):
                    with obs.tracer.span("bench", parent=NEW_TRACE):
                        fn()
                samples.append((time.perf_counter() - t) / n * 1e6)
            key = name if inline else f"{name}_no_inline_validation"
            res[key] = {"us_per_call_best": round(min(samples), 1), "us_per_call_median": round(sorted(samples)[2], 1)}
    return res


def _trace_rows(tracer, trace_id):
    spans = tracer.trace(trace_id)
    if not spans:
        return []
    by = {s.span_id: s for s in spans}

    def depth(s):
        d = 0
        while s.parent_id in by:
            s, d = by[s.parent_id], d + 1
        return d
    t0 = spans[0].start_ms
    return [{"name": s.name, "service": s.service, "depth": depth(s), "start_ms": round(s.start_ms - t0, 2),
             "dur_ms": round(s.dur_ms or 0, 2), "status": s.status, "thread": "lane" if s.thread != "MainThread" else "main",
             "span_id": s.span_id, "parent_id": s.parent_id} for s in spans]


def analyse_run(gw, res, cohort=None):
    cohort = cohort or d56.COHORT
    obs, M = gw.obs, gw.obs.metrics
    recs = obs.logger.records
    endpoints = []
    for eid in sorted(gw.latency):
        if eid == "none":
            continue
        lat = gw.latency[eid]
        ep = d59.EP_BY_ID.get(eid) or {}
        st = M.by("zecpath_http_requests_total", "status_class", endpoint=eid)
        endpoints.append({"endpoint": eid, "method": ep.get("method"), "path": ep.get("path"), "service": ep.get("service"),
                          "n": len(lat), "p50_ms": round(pct(lat, 50), 3), "p95_ms": round(pct(lat, 95), 3),
                          "p99_ms": round(pct(lat, 99), 3), "hist_p95_ms": round(M.quantile("zecpath_http_request_duration_ms", 0.95, endpoint=eid), 3),
                          "slo_ms": ep.get("slo_p95_ms"), "slow": sum(1 for x in lat if ep.get("slo_p95_ms") and x > ep["slo_p95_ms"]),
                          "status_classes": st})
    calls = collections.Counter()
    for (svc, outcome), v in gw.calls.items():
        calls[f"{svc}|{outcome}"] += v
    inference = {op: {"n": M.hist("zecpath_ai_inference_duration_ms", operation=op)["count"],
                      "p50_ms": round(M.quantile("zecpath_ai_inference_duration_ms", 0.5, operation=op) or 0, 2),
                      "p95_ms": round(M.quantile("zecpath_ai_inference_duration_ms", 0.95, operation=op) or 0, 2)}
                 for op in ENGINE_NAME if M.hist("zecpath_ai_inference_duration_ms", operation=op)["count"]}
    by_stream = collections.Counter(r["stream"] for r in recs)
    by_event = collections.Counter(r["event"] for r in recs)
    by_level = collections.Counter(r["level"] for r in recs)
    examples = {}
    for r in recs:
        k = r["event"] if r["event"] != "model.output" else f"model.output/{r['attrs']['operation']}"
        if r["event"] == "error.ai_call" and r["attrs"]["code"] != "ZE-306":
            continue
        examples.setdefault(k, r)
    blob = "\n".join(canon(r) for r in recs) + "\n".join(canon(s.attrs) for s in obs.tracer.spans)
    toks = sensitive_tokens(cohort)
    leaks = {t: blob.count(t) for t in toks if t in blob}
    pii = pii_scan(blob)
    if pii:
        M.inc("zecpath_log_pii_leaks_total", None, sum(pii.values()))
    traces = collections.Counter(s.trace_id for s in obs.tracer.spans)
    e01 = res["rows"]["E01"]
    job_span = next((s for s in obs.tracer.spans if s.attrs.get("job_id") == e01.get("rounds_job")), None)
    waterfall = _trace_rows(obs.tracer, job_span.trace_id) if job_span else []
    dec = next((x for x in recs if x["stream"] == "api" and x["attrs"]["endpoint"] == "DEC-1"
                and x["application_id"] == e01["application_id"]), None)
    dec_trace = _trace_rows(obs.tracer, dec["trace_id"]) if dec else []
    span_ids = {s.span_id for s in obs.tracer.spans}
    traced = [r for r in recs if r["stream"] in ("model", "error", "job") and r["span_id"]]
    # accuracy: AI vs reviewer panel
    rv = res["reviews"]
    cats = ["Selected", "Hold", "Rejected"]
    conf = {a: {b: sum(1 for x in rv.values() if x["ai"] == a and x["final"] == b) for b in cats} for a in cats}
    stage = {}
    for c in cohort:
        app = res["rows"][c["id"]]["application_id"]
        labels = {r["round"]: r["label"] for r in gw.db.all("round_scores", application_id=app)}
        for rnd in ("ats", "screening", "hr", "technical"):
            h = c["human"].get(rnd)
            if h is None or labels.get(rnd) is None:
                continue
            ok = labels[rnd] == h
            stage.setdefault(rnd, [0, 0])
            stage[rnd][0] += ok
            stage[rnd][1] += 1
            M.inc("zecpath_round_label_agreement_total", {"round": rnd, "agree": str(ok).lower()})
    gold = gold_eval(gw)
    # audit
    aud = obs.audit
    ver = DecisionAuditLog.verify(aud.entries, aud.checkpoints)
    dec_rows = {r["application_id"] for r in gw.db.all("decisions")}
    rev_rows = {r["application_id"] for r in gw.db.all("decision_reviews")}
    dec_aud = {e["application_id"] for e in aud.entries if e["type"] == "decision.recommended"}
    rev_aud = {e["application_id"] for e in aud.entries if e["type"] == "decision.reviewed"}
    try:
        with open(os.path.join(find_root(), *DAY59_JSON), encoding="utf-8") as f:
            d59rows = {r["candidate"]: r.get("decision") or {} for r in json.load(f)["integration_run"]["cohort"]}
    except (OSError, KeyError, ValueError):
        d59rows = {}
    parity = [{"candidate": cid, "day59": [d59rows.get(cid, {}).get("category"), d59rows.get(cid, {}).get("rule")],
               "day61": [(r.get("decision") or {}).get("category"), (r.get("decision") or {}).get("rule")]}
              for cid, r in res["rows"].items()]
    for p in parity:
        p["same"] = p["day59"] == p["day61"]
    groups = sorted(({**g, "actions": dict(g["actions"])} for g in obs.errors.values()), key=lambda g: -g["count"])
    return {
        "requests": {"total": sum(len(v) for v in gw.latency.values()),
                     "by_status_class": M.by("zecpath_http_requests_total", "status_class"),
                     "api_audit_rows": len(gw.db.all("api_audit"))},
        "endpoints": endpoints, "ai_calls": dict(calls), "inference": inference,
        "jobs": M.by("zecpath_jobs_total", "outcome"), "webhooks": M.by("zecpath_webhook_deliveries_total", "outcome"),
        "logs": {"kept": len(recs), "sampled_out": obs.logger.dropped.get("sampled_out", 0),
                 "by_stream": dict(by_stream), "by_event": dict(by_event), "by_level": dict(by_level),
                 "schema_violations": len(obs.logger.violations), "violations": obs.logger.violations[:5],
                 "redactions": dict(obs.logger.redactor.hits), "pii_detector_hits": pii,
                 "sensitive_tokens_checked": len(toks), "sensitive_token_leaks": leaks,
                 "bytes_per_record": round(len(blob.encode()) / max(1, len(recs)))},
        "examples": examples,
        "tracing": {"traces": len(traces), "spans": len(obs.tracer.spans),
                    "spans_per_trace": summ(list(traces.values()), 1),
                    "records_with_known_span": f"{sum(r['span_id'] in span_ids for r in traced)}/{len(traced)}",
                    "propagation": res["propagation"], "e01_interview_trace": waterfall,
                    "e01_decision_trace": dec_trace},
        "errors": {"groups": groups, "records": by_stream.get("error", 0)},
        "accuracy": {"agreement": sum(x["ai"] == x["final"] for x in rv.values()), "reviews": len(rv),
                     "confusion": conf, "overrides": [{"candidate": k, **v} for k, v in rv.items() if v["action"] == "override"],
                     "per_round_vs_panel": {k: {"agree": a, "n": n} for k, (a, n) in stage.items()}, "gold": gold},
        "audit": {"entries": len(aud.entries), "by_type": dict(collections.Counter(e["type"] for e in aud.entries)),
                  "checkpoints": aud.checkpoints, "verify": ver, "tamper_tests": aud.tamper_tests(),
                  "decisions_with_entry": f"{len(dec_rows & dec_aud)}/{len(dec_rows)}",
                  "reviews_with_entry": f"{len(rev_rows & rev_aud)}/{len(rev_rows)}",
                  "sample_entry": next(e for e in aud.entries if e["type"] == "decision.recommended"),
                  "lineage_E09": obs.lineage(res["rows"]["E09"]["application_id"])},
        "parity": {"same": sum(p["same"] for p in parity), "n": len(parity), "rows": parity},
        "canary": res["canary"], "probes": res["probes"], "reviews": res["reviews"],
        "metrics_exposition_excerpt": M.render(["zecpath_ai_calls_total", "zecpath_decision_reviews_total",
                                                "zecpath_circuit_breaker_state"]).splitlines()[:40],
        "series": {k: M.series[k] for k in M.series}, "rejected_series": dict(M.rejected),
    }


# ---------------------------------------------------------------------------
# 8) Simulated production week + alert evaluation (designed rules vs naive rules)
# ---------------------------------------------------------------------------
IST = dt.timezone(dt.timedelta(hours=5, minutes=30))
WEEK_START = dt.datetime(2026, 10, 12, 0, 0, tzinfo=IST)            # Monday
DAYS = 7
MINUTES = DAYS * 1440
DAY_NAMES = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
SIM_SERVICES = ["gateway"] + AI_SERVICES
TRAFFIC = {"applications_per_weekday": 3000, "weekend_factor": 0.35, "peak_hour": 12.5, "peak_width_h": 3.2,
           "night_floor": 0.12, "prod_latency_factor": 1.6, "network_ms": 12.0}
REACH = {"gateway": 1.0, "resume_parsing": 1.0, "ats_scoring": 1.0, "screening": 0.62, "interview": 0.34, "decision": 0.34}
BASELINE = {"p_5xx": 0.0008, "p_slow_floor": 0.003, "auth_fail_per_min": 0.15, "agree": 0.87, "fail_safe": 0.004,
            "fresher_mix": 0.08, "ats_main": (71.0, 12.0), "ats_fresher": (50.0, 11.0), "webhook_fail": 0.005,
            "interview_workers": 6, "interview_job_s": 45.0}
WEBHOOK_OFFSETS_MIN = [0, 1, 2, 7, 37, 157]           # Day 59 schedule 0, 10 s, 60 s, 300 s, 1800 s, 7200 s (cumulative)
DEFAULT_CALLS = {"gateway": 1.7, "resume_parsing": 2.1, "ats_scoring": 2.0, "screening": 6.5, "interview": 2.0,
                 "decision": 3.0}


def at(day, hour, minute=0):
    return day * 1440 + hour * 60 + minute


def clock_of(m):
    return f"{DAY_NAMES[min(m // 1440, 6)]} {(m % 1440) // 60:02d}:{m % 60:02d}"


INCIDENTS = [
    {"id": "I1", "title": "ATS scoring dependency outage", "service": "ats_scoring", "signal": "err",
     "start": at(1, 10, 30), "end": at(1, 11, 10), "effect": {"err": 0.97}, "expect": ["AL-01", "AL-04"]},
    {"id": "I2", "title": "Screening release with a 5% error regression (rolled back 17:30)", "service": "screening",
     "signal": "err", "start": at(2, 9, 0), "end": at(2, 17, 30), "effect": {"err": 0.05}, "expect": ["AL-02"]},
    {"id": "I3", "title": "Machine-test sandbox slowdown: interview jobs 8x slower", "service": "interview",
     "signal": "queue", "start": at(3, 13, 0), "end": at(3, 16, 30), "effect": {"job_slowdown": 8.0}, "expect": ["AL-06"]},
    {"id": "I4", "title": "ATS score drift: a new fresher requisition shifts the input mix", "service": "ats_scoring",
     "signal": "drift", "start": at(4, 8, 0), "end": MINUTES - 1, "effect": {"fresher_mix": 0.55}, "expect": ["AL-08"]},
    {"id": "I5", "title": "Hiring managers override Hold recommendations on one requisition", "service": "decision",
     "signal": "accuracy", "start": at(3, 12, 0), "end": at(5, 12, 0), "effect": {"agree": 0.62}, "expect": ["AL-09"]},
    {"id": "I6", "title": "Credential-stuffing burst on the token endpoint", "service": "gateway", "signal": "auth",
     "start": at(5, 21, 0), "end": at(5, 21, 12), "effect": {"auth_fail_per_min": 60}, "expect": ["AL-13"]},
    {"id": "I7", "title": "ATS-connector webhook receiver down for 3 h", "service": "webhooks", "signal": "webhook",
     "start": at(6, 2, 0), "end": at(6, 5, 0), "effect": {"webhook_down": True}, "expect": ["AL-14"]},
]


def _poisson(rng, lam):
    if lam <= 0:
        return 0
    if lam > 30:
        return max(0, int(round(rng.gauss(lam, math.sqrt(lam)))))
    k, p, l_ = 0, 1.0, math.exp(-lam)
    while True:
        p *= rng.random()
        if p <= l_:
            return k
        k += 1


def _binom(rng, n, p):
    if n <= 0 or p <= 0:
        return 0
    if p >= 1:
        return n
    return rng.binomialvariate(n, p) if hasattr(rng, "binomialvariate") else sum(rng.random() < p for _ in range(n))


def profile_from_run(gw):
    """Calls per application and production latency per service, taken from the instrumented cohort run."""
    n_apps = len(d56.COHORT)
    calls, lat = collections.Counter(), collections.defaultdict(list)
    slow = collections.Counter()
    for eid, xs in gw.latency.items():
        ep = d59.EP_BY_ID.get(eid)
        if not ep:
            continue
        calls[ep["service"]] += len(xs)
        for x in xs:
            y = x * TRAFFIC["prod_latency_factor"] + TRAFFIC["network_ms"]
            lat[ep["service"]].append(y)
            slow[ep["service"]] += bool(ep.get("slo_p95_ms") and y > ep["slo_p95_ms"])
    cpa = {s: round(calls[s] / n_apps, 2) if calls[s] else DEFAULT_CALLS[s] for s in SIM_SERVICES}
    p_slow = {s: round(max(BASELINE["p_slow_floor"], slow[s] / max(1, len(lat[s]))), 4) for s in SIM_SERVICES}
    p95 = {s: round(pct(lat[s], 95), 1) if lat[s] else 50.0 for s in SIM_SERVICES}
    return {"calls_per_app": cpa, "p_slow": p_slow, "p95_ms": p95}


class ProductionWeek:
    """Minute-by-minute model of one production week (Mon 12 - Sun 18 Oct 2026, IST): traffic with a diurnal and
    weekend shape, per-service requests / 5xx / slow requests, authentication failures, ATS scores (for drift), human
    reviews, fail-safe decisions, the interview job queue and webhook deliveries, plus 7 incidents and 10 short
    noise blips. Rates come from the instrumented run where it has them; the rest are stated assumptions."""

    def __init__(self, profile=None, seed=SEED, incidents=INCIDENTS, noise=True):
        p = profile or {"calls_per_app": DEFAULT_CALLS, "p_slow": {s: 0.003 for s in SIM_SERVICES},
                        "p95_ms": {s: 50.0 for s in SIM_SERVICES}}
        self.profile, self.seed, self.incidents = p, seed, incidents
        rng = random.Random(seed + 1)
        self.noise = []
        while noise and len(self.noise) < 10:
            m = rng.randrange(60, MINUTES - 60)
            if any(i["start"] - 30 <= m <= i["end"] + 30 for i in incidents if i["end"] - i["start"] < 1000):
                continue
            svc = rng.choice(AI_SERVICES)
            kind = rng.choice(["err", "err", "slow"])
            self.noise.append({"id": f"N{len(self.noise) + 1}", "service": svc, "start": m, "end": m + rng.randint(1, 3),
                               "effect": {kind: round(rng.uniform(0.04, 0.12) if kind == "err" else rng.uniform(0.2, 0.4), 3)}})
        f = []
        for minute in range(1440):
            h = minute / 60
            f.append(TRAFFIC["night_floor"] + (1 - TRAFFIC["night_floor"]) *
                     math.exp(-((h - TRAFFIC["peak_hour"]) / TRAFFIC["peak_width_h"]) ** 2))
        F = sum(f)
        self.lam = [TRAFFIC["applications_per_weekday"] * f[m % 1440] / F *
                    (TRAFFIC["weekend_factor"] if m // 1440 >= 5 else 1.0) for m in range(MINUTES)]
        self.fx = [[] for _ in range(MINUTES)]
        for ev in list(incidents) + self.noise:
            for m in range(max(0, ev["start"]), min(MINUTES, ev["end"] + 1)):
                self.fx[m].append(ev)

    def _eff(self, m, key, service=None, default=None):
        vals = [e["effect"][key] for e in self.fx[m] if key in e["effect"] and (service is None or e["service"] == service)]
        return max(vals) if vals else default

    def run(self):
        rng = random.Random(self.seed)
        ref_rng = random.Random(self.seed + 7)
        ref = sorted(self._ats(ref_rng, BASELINE["fresher_mix"]) for _ in range(20000))
        self.edges = [ref[int(len(ref) * k / 10)] for k in range(1, 10)]
        cpa, p_slow = self.profile["calls_per_app"], self.profile["p_slow"]
        self.req = {s: [0] * MINUTES for s in SIM_SERVICES}
        self.err = {s: [0] * MINUTES for s in SIM_SERVICES}
        self.slow = {s: [0] * MINUTES for s in SIM_SERVICES}
        self.apps, self.auth_fail = [0] * MINUTES, [0] * MINUTES
        self.decisions, self.failsafe = [0] * MINUTES, [0] * MINUTES
        self.depth, self.oldest = [0] * MINUTES, [0] * MINUTES
        self.wh_att, self.wh_fail, self.wh_dead = [0] * MINUTES, [0] * MINUTES, [0] * MINUTES
        self.score_bins = [[0] * 10 for _ in range(DAYS * 24)]
        self.reviews = []
        queue, credit = collections.deque(), 0.0
        pending = collections.defaultdict(list)
        for m in range(MINUTES):
            lam = self.lam[m]
            self.apps[m] = apps = _poisson(rng, lam)
            for s in SIM_SERVICES:
                n = _poisson(rng, lam * REACH[s] * cpa[s])
                pe = max(BASELINE["p_5xx"], self._eff(m, "err", s, 0.0))
                ps = max(p_slow[s], self._eff(m, "slow", s, 0.0))
                self.req[s][m] = n
                self.err[s][m] = e = _binom(rng, n, pe)
                self.slow[s][m] = _binom(rng, n - e, ps)
            self.auth_fail[m] = _poisson(rng, self._eff(m, "auth_fail_per_min", None, BASELINE["auth_fail_per_min"]))
            mix = self._eff(m, "fresher_mix", None, BASELINE["fresher_mix"])
            hb = self.score_bins[m // 60]
            for _ in range(apps):
                hb[bisect.bisect_right(self.edges, self._ats(rng, mix))] += 1
            d = _poisson(rng, lam * REACH["decision"])
            self.decisions[m], self.failsafe[m] = d, _binom(rng, d, BASELINE["fail_safe"])
            pa = self._eff(m, "agree", None, BASELINE["agree"])
            for _ in range(_poisson(rng, lam * REACH["decision"] * 0.95)):
                self.reviews.append((m, rng.random() < pa))
            for _ in range(_poisson(rng, lam * REACH["interview"])):
                queue.append(m)
            cap = BASELINE["interview_workers"] * 60.0 / (BASELINE["interview_job_s"] * self._eff(m, "job_slowdown", None, 1.0))
            credit += cap
            while queue and credit >= 1:
                queue.popleft()
                credit -= 1
            if not queue:
                credit = min(credit, cap)
            self.depth[m], self.oldest[m] = len(queue), (m - queue[0]) if queue else 0
            for _ in range(_poisson(rng, lam * REACH["decision"] * 2 * 0.9)):
                pending[m].append(0)
            down = bool(self._eff(m, "webhook_down", None, False))
            for a in pending.pop(m, []):
                self.wh_att[m] += 1
                if down or rng.random() < BASELINE["webhook_fail"]:
                    self.wh_fail[m] += 1
                    if a + 1 < len(WEBHOOK_OFFSETS_MIN):
                        pending[m + WEBHOOK_OFFSETS_MIN[a + 1] - WEBHOOK_OFFSETS_MIN[a]].append(a + 1)
                    else:
                        self.wh_dead[m] += 1
        self.psi = self._psi()
        return self

    @staticmethod
    def _ats(rng, mix):
        mu, sd = BASELINE["ats_fresher"] if rng.random() < mix else BASELINE["ats_main"]
        return min(100.0, max(0.0, rng.gauss(mu, sd)))

    def _psi(self):
        out = []
        for h in range(DAYS * 24):
            counts = [sum(self.score_bins[k][b] for k in range(max(0, h - 23), h + 1)) for b in range(10)]
            n = sum(counts)
            if n < 300:
                out.append(None)
                continue
            out.append(round(sum((c / n - 0.1) * math.log(max(c / n, 1e-4) / 0.1) for c in counts), 4))
        return out


def _prefix(xs):
    p = [0]
    for x in xs:
        p.append(p[-1] + x)
    return p


def _win(p, m, w):
    return p[m + 1] - p[max(0, m + 1 - w)]


def _episodes(fire):
    eps, start = [], None
    for m, f in enumerate(fire):
        if f and start is None:
            start = m
        elif not f and start is not None:
            eps.append((start, m - 1))
            start = None
    if start is not None:
        eps.append((start, len(fire) - 1))
    return eps


def _hold(cond, for_min, keep_min=0):
    """Prometheus 'for' (condition must hold for_min minutes) and 'keep_firing_for' (stay firing keep_min minutes
    after the condition clears)."""
    out, run, last, firing = [False] * len(cond), 0, None, False
    for m, c in enumerate(cond):
        if c:
            run += 1
            if firing or run >= max(1, for_min):
                firing, last = True, m
        else:
            run = 0
            if firing and m - last > keep_min:
                firing = False
        out[m] = firing
    return out


def _review_windows(reviews, k):
    """agreement of the last k reviews at the end of each minute (None until k reviews exist)."""
    out, agree, idx = [None] * MINUTES, _prefix([int(a) for _, a in reviews]), 0
    for m in range(MINUTES):
        while idx < len(reviews) and reviews[idx][0] <= m:
            idx += 1
        if idx >= k:
            out[m] = (agree[idx] - agree[idx - k]) / k
    return out


def evaluate_alerts(week):
    W = week
    P = {s: (_prefix(W.req[s]), _prefix(W.err[s]), _prefix(W.slow[s])) for s in SIM_SERVICES}
    af, dec, fs = _prefix(W.auth_fail), _prefix(W.decisions), _prefix(W.failsafe)
    wa, wf, wd = _prefix(W.wh_att), _prefix(W.wh_fail), _prefix(W.wh_dead)
    agree200, agree20 = _review_windows(W.reviews, 200), _review_windows(W.reviews, 20)
    psi_m = [W.psi[m // 60 - 1] if m >= 60 else None for m in range(MINUTES)]     # last completed hour

    def ratio(s, m, w, which):
        r = _win(P[s][0], m, w)
        return (_win(P[s][which], m, w) / r) if r else 0.0, r
    designed = {}
    for rule in ALERT_RULES:
        rid = rule["id"]
        conds = {}
        if rid in ("AL-01", "AL-02", "AL-03", "AL-04", "AL-07"):
            for s in AI_SERVICES:
                c = []
                for m in range(MINUTES):
                    if rid == "AL-01":
                        (a, n1), (b, _) = ratio(s, m, 60, 1), ratio(s, m, 5, 1)
                        c.append(n1 >= 20 and a > 14.4 * 0.005 and b > 14.4 * 0.005)
                    elif rid == "AL-02":
                        (a, n1), (b, _) = ratio(s, m, 360, 1), ratio(s, m, 30, 1)
                        c.append(n1 >= 50 and a > 6 * 0.005 and b > 6 * 0.005)
                    elif rid == "AL-03":
                        (a, n1), (b, _) = ratio(s, m, 60, 2), ratio(s, m, 5, 2)
                        c.append(n1 >= 20 and a > 6 * 0.05 and b > 6 * 0.05)
                    elif rid == "AL-04":                # breaker: >= 5 failures and most calls failing (3 m)
                        a, n1 = ratio(s, m, 3, 1)
                        c.append(a * n1 >= 5 and a >= 0.5)
                    else:
                        (a, n1), (b, _) = ratio(s, m, 10, 1), ratio(s, m, 2, 1)
                        c.append(n1 >= 50 and a > 0.10 and b > 0.10)
                conds[s] = c
        elif rid == "AL-05":
            conds["interview"] = [d > 300 for d in W.depth]
        elif rid == "AL-06":
            conds["interview"] = [o > 15 for o in W.oldest]
        elif rid == "AL-08":
            conds["ats_scoring"] = [m >= 120 and psi_m[m] is not None and psi_m[m - 60] is not None
                                    and psi_m[m] > 0.20 and psi_m[m - 60] > 0.20 for m in range(MINUTES)]
        elif rid == "AL-09":
            conds["decision"] = [a is not None and a < 0.80 for a in agree200]
        elif rid == "AL-10":
            conds["decision"] = [_win(fs, m, 60) >= 5 and _win(fs, m, 60) / _win(dec, m, 60) > 0.05 for m in range(MINUTES)]
        elif rid == "AL-13":
            conds["gateway"] = [_win(af, m, 5) > 30 for m in range(MINUTES)]
        elif rid == "AL-14":
            conds["webhooks"] = [(_win(wa, m, 30) >= 5 and _win(wf, m, 30) / _win(wa, m, 30) > 0.25) or _win(wd, m, 60) > 0
                                 for m in range(MINUTES)]
        else:
            continue                                    # AL-11 / AL-12 watch the audit and log pipeline (run checks)
        designed[rid] = {k: _hold(c, rule["for_min"], rule["keep_firing_min"]) for k, c in conds.items()}
    for rid, fires in designed.items():                 # inhibition
        for inh in RULE_BY_ID[rid].get("inhibited_by", []):
            for k in fires:
                other = designed.get(inh, {}).get(k)
                if other:
                    fires[k] = [f and not o for f, o in zip(fires[k], other)]
    naive = {}
    for s in AI_SERVICES:
        naive.setdefault("NV-1", {})[s] = [W.req[s][m] > 0 and W.err[s][m] / W.req[s][m] > 0.01 for m in range(MINUTES)]
        naive.setdefault("NV-2", {})[s] = [W.req[s][m] > 0 and W.slow[s][m] / W.req[s][m] > 0.05 for m in range(MINUTES)]
    naive["NV-3"] = {"interview": [d > 20 for d in W.depth]}
    naive["NV-4"] = {"ats_scoring": [p is not None and p > 0.10 for p in psi_m]}
    naive["NV-5"] = {"decision": [a is not None and a < 0.80 for a in agree20]}
    naive["NV-6"] = {"gateway": [x > 10 for x in W.auth_fail]}
    naive["NV-7"] = {"webhooks": [x > 0 for x in W.wh_fail]}
    sev = {r["id"]: r["severity"] for r in ALERT_RULES} | {r["id"]: r["severity"] for r in NAIVE_RULES}
    return {"designed": _score(designed, sev, W, group=True), "naive": _score(naive, sev, W, group=False),
            "series": {"psi": W.psi, "agree200": [agree200[h * 60 + 59] for h in range(DAYS * 24)]}}


def _score(fires, sev, W, group):
    eps = []
    for rid, by in fires.items():
        for key, f in by.items():
            for s, e in _episodes(f):
                eps.append({"rule": rid, "key": key, "severity": sev[rid], "start": s, "end": e,
                            "start_at": clock_of(s), "minutes": e - s + 1})
    eps.sort(key=lambda x: x["start"])
    for e in eps:
        e["incident"] = next((i["id"] for i in W.incidents if i["service"] == e["key"] and i["signal"] == SIGNAL_OF[e["rule"]]
                              and i["start"] <= e["start"] <= i["end"] + 60), None)
    # notifications: grouped by (service, severity) within 5 min for the designed set; one per episode for naive
    notes, last = [], {}
    for e in eps:
        g = (e["key"], e["severity"])
        if group and g in last and e["start"] - last[g] <= 5:
            last[g] = e["start"]
            continue
        last[g] = e["start"]
        notes.append(e)
    per_inc = []
    for i in W.incidents:
        hit = [e for e in eps if e["incident"] == i["id"]]
        first = min(hit, key=lambda e: e["start"]) if hit else None
        per_inc.append({"incident": i["id"], "title": i["title"], "service": i["service"], "start_at": clock_of(i["start"]),
                        "detected": bool(hit), "first_rule": first["rule"] if first else None,
                        "mttd_min": first["start"] - i["start"] if first else None,
                        "rules": sorted({e["rule"] for e in hit}),
                        "expected_fired": all(any(e["rule"] == x for e in hit) for x in i.get("expect", []))})
    pages = [n for n in notes if n["severity"] in ("P1", "P2")]
    tickets = [n for n in notes if n["severity"] == "P3"]
    per_hour = {"incident": [0] * (DAYS * 24), "false": [0] * (DAYS * 24)}
    for n in pages:
        per_hour["false" if n["incident"] is None else "incident"][n["start"] // 60] += 1
    return {"episodes": len(eps), "notifications": len(notes), "pages": len(pages), "tickets": len(tickets),
            "pages_per_hour": per_hour,
            "false_pages": sum(1 for n in pages if n["incident"] is None),
            "false_tickets": sum(1 for n in tickets if n["incident"] is None),
            "incidents_detected": sum(p["detected"] for p in per_inc), "incidents": per_inc,
            "by_rule": dict(collections.Counter(e["rule"] for e in notes)),
            "false_by_rule": dict(collections.Counter(n["rule"] for n in notes if n["incident"] is None)),
            "timeline": [{k: e[k] for k in ("rule", "key", "severity", "start", "end", "start_at", "incident")}
                         for e in notes if e["severity"] in ("P1", "P2", "P3")][:400]}


def alert_robustness(profile, seeds=range(SEED, SEED + 10)):
    """The same incidents on 10 differently-seeded weeks: are the results a property of the rules or of one seed?"""
    rows = []
    for s in seeds:
        ev = evaluate_alerts(ProductionWeek(profile, seed=s).run())
        D, N = ev["designed"], ev["naive"]
        rows.append({"seed": s, "designed": {"detected": D["incidents_detected"], "pages": D["pages"],
                                             "false_pages": D["false_pages"], "tickets": D["tickets"],
                                             "false_tickets": D["false_tickets"],
                                             "expected_fired": all(i["expected_fired"] for i in D["incidents"]),
                                             "mttd_min": {i["incident"]: i["mttd_min"] for i in D["incidents"]}},
                     "naive": {"detected": N["incidents_detected"], "pages": N["pages"], "false_pages": N["false_pages"],
                               "tickets": N["tickets"], "false_tickets": N["false_tickets"],
                               "mttd_min": {i["incident"]: i["mttd_min"] for i in N["incidents"]}}})
    tot = {k: {x: sum(r[k][x] for r in rows) for x in ("detected", "pages", "false_pages", "tickets", "false_tickets")}
           for k in ("designed", "naive")}
    med = {k: {i["id"]: pct([r[k]["mttd_min"][i["id"]] for r in rows if r[k]["mttd_min"][i["id"]] is not None], 50)
               for i in INCIDENTS} for k in ("designed", "naive")}
    return {"weeks": len(rows), "incidents": len(rows) * len(INCIDENTS), "totals": tot, "median_mttd_min": med,
            "expected_rules_fired_all_weeks": all(r["designed"]["expected_fired"] for r in rows), "rows": rows}


def week_summary(W):
    hours = DAYS * 24
    out = {"applications": sum(W.apps), "requests": {s: sum(W.req[s]) for s in SIM_SERVICES}}
    slo = {}
    for s in AI_SERVICES:
        r, e, sl = sum(W.req[s]), sum(W.err[s]), sum(W.slow[s])
        slo[s] = {"requests": r, "errors": e, "availability": round(1 - e / r, 5), "error_ratio": round(e / r, 5),
                  "budget_30d_consumed_pct": round(e / r / 0.005 * 7 / 30 * 100, 1), "slow_ratio": round(sl / r, 4)}
    out["slo"] = slo
    hourly = {}
    for s in AI_SERVICES:
        hourly[s] = {"requests": [sum(W.req[s][h * 60:(h + 1) * 60]) for h in range(hours)],
                     "errors": [sum(W.err[s][h * 60:(h + 1) * 60]) for h in range(hours)],
                     "rpm": [round(sum(W.req[s][h * 60:(h + 1) * 60]) / 60, 2) for h in range(hours)],
                     "err_ratio": [round(sum(W.err[s][h * 60:(h + 1) * 60]) / max(1, sum(W.req[s][h * 60:(h + 1) * 60])), 4)
                                   for h in range(hours)]}
    out["hourly"] = hourly
    out["hourly"]["queue_depth_max"] = [max(W.depth[h * 60:(h + 1) * 60]) for h in range(hours)]
    out["hourly"]["oldest_job_min_max"] = [max(W.oldest[h * 60:(h + 1) * 60]) for h in range(hours)]
    out["hourly"]["auth_fail"] = [sum(W.auth_fail[h * 60:(h + 1) * 60]) for h in range(hours)]
    out["hourly"]["webhook_fail"] = [sum(W.wh_fail[h * 60:(h + 1) * 60]) for h in range(hours)]
    out["hourly"]["applications"] = [sum(W.apps[h * 60:(h + 1) * 60]) for h in range(hours)]
    out["hourly"]["psi"] = W.psi
    out["reviews"] = len(W.reviews)
    out["agreement_week"] = round(sum(a for _, a in W.reviews) / max(1, len(W.reviews)), 4)
    out["dead_letters"] = sum(W.wh_dead)
    out["noise_blips"] = W.noise
    return out


# ---------------------------------------------------------------------------
# 9) Monitoring dashboard design
# ---------------------------------------------------------------------------
def _p(pid, title, viz, metrics, query, unit="", thresholds=None, note=""):
    return {"id": pid, "title": title, "viz": viz, "metrics": metrics, "query": query, "unit": unit,
            "thresholds": thresholds, "note": note}


DASHBOARDS = [
    {"id": "D1", "title": "Hiring Pipeline - candidate processing stats", "audience": "recruiting ops, hiring managers",
     "refresh": "5 m", "variables": ["tenant", "requisition", "time range"], "panels": [
        _p("D1.1", "Applications received", "stat", ["M-20"],
           "sum(increase(zecpath_pipeline_events_total{type=\"application.received\",requisition=~\"$req\"}[$__range]))"),
        _p("D1.2", "Stage funnel: received -> parsed -> ATS -> screened -> interviewed -> decided -> reviewed", "funnel",
           ["M-20"], "sum by (type) (increase(zecpath_pipeline_events_total{requisition=~\"$req\"}[$__range]))",
           note="ordered by pipeline stage; conversion % between bars"),
        _p("D1.3", "Applications per hour: received vs decided", "timeseries", ["M-20"],
           "sum by (type) (rate(zecpath_pipeline_events_total{type=~\"application.received|decision.recommended\"}[1h])) * 3600"),
        _p("D1.4", "Time in stage (median / p90)", "table", ["M-05"],
           "histogram_quantile(0.5|0.9, sum by (le, stage) (rate(zecpath_stage_lead_time_hours_bucket[7d])))", "h",
           {"screening p90": "> 72 h amber"}),
        _p("D1.5", "Waiting for a human review", "stat", ["M-20"],
           "sum(increase(...{type=\"decision.recommended\"}[30d])) - sum(increase(...{type=\"decision.finalized\"}[30d]))",
           thresholds={"amber": "> 50", "red": "> 150"}),
        _p("D1.6", "Parse failures and human-alternative routes", "stat", ["M-20", "M-23"],
           "increase(zecpath_pipeline_events_total{type=\"resume.failed\"}[1d]); "
           "increase(zecpath_consent_routes_total{route=\"human_alternative\"}[1d])"),
    ]},
    {"id": "D2", "title": "Interview Outcomes - interview success rates", "audience": "hiring managers, recruiting leads",
     "refresh": "15 m", "variables": ["tenant", "requisition", "round", "time range"], "panels": [
        _p("D2.1", "Pass rate per round", "bar", ["M-21"],
           "sum by (round) (increase(zecpath_round_outcomes_total{label=\"advance\"}[$__range])) / "
           "sum by (round) (increase(zecpath_round_outcomes_total{label=~\"advance|review|reject\"}[$__range]))", "%"),
        _p("D2.2", "Pass rate by requisition x round", "heatmap", ["M-21"],
           "same ratio, sum by (requisition, round)", "%", note="cells with n < 5 are hidden (privacy)"),
        _p("D2.3", "Recommendations: Selected / Hold / Rejected", "donut", ["M-22"],
           "sum by (category) (increase(zecpath_decisions_total[$__range]))"),
        _p("D2.4", "Decision rules fired", "bar", ["M-22"], "sum by (rule) (increase(zecpath_decisions_total[$__range]))"),
        _p("D2.5", "Interview-to-Selected rate, 7-day rolling", "timeseries", ["M-22", "M-20"],
           "sum(increase(zecpath_decisions_total{category=\"Selected\"}[7d])) / "
           "sum(increase(zecpath_pipeline_events_total{type=\"interview.completed\"}[7d]))", "%"),
        _p("D2.6", "Integrity tags and integrity holds", "table", ["M-21", "M-22"],
           "sum by (label) (increase(zecpath_round_outcomes_total{round=\"integrity\"}[$__range]))",
           note="context only, never a score (Day 52)"),
    ]},
    {"id": "D3", "title": "AI Service Health - response time and failure rates", "audience": "platform / SRE on-call",
     "refresh": "30 s", "variables": ["service", "endpoint", "env"], "panels": [
        _p("D3.1", "SLO status per AI API: availability and error budget left", "stat row", ["M-11"],
           "1 - (sum by (service)(increase(zecpath_http_requests_total{status_class=\"5xx\"}[30d])) / "
           "sum by (service)(increase(zecpath_http_requests_total[30d])))", "%", {"red": "< 99.5%", "amber": "budget < 25%"}),
        _p("D3.2", "Requests per second and 5xx ratio per service", "timeseries", ["M-11"], "K-08 + rate()", "rps / %"),
        _p("D3.3", "p50 / p95 / p99 latency per endpoint vs its SLO", "timeseries", ["M-01"], "K-01", "ms",
           {"line": "endpoint slo_p95_ms"}),
        _p("D3.4", "Inference time per AI operation", "heatmap", ["M-02"], "rate(zecpath_ai_inference_duration_ms_bucket[5m])",
           "ms"),
        _p("D3.5", "Top error fingerprints (code, service, where, count, trace link)", "table", ["M-13"],
           "LogQL: {stream=\"error\"} | json | count by (attrs_fingerprint)", note="row click -> trace view"),
        _p("D3.6", "Circuit breakers", "state timeline", ["M-17"], "zecpath_circuit_breaker_state"),
        _p("D3.7", "Job queue: depth, oldest due job, dead letters", "timeseries", ["M-18", "M-19", "M-14"],
           "zecpath_queue_depth; zecpath_job_oldest_queued_seconds; increase(zecpath_jobs_total{outcome=\"dead_lettered\"}[1h])",
           thresholds={"oldest": "> 900 s red"}),
        _p("D3.8", "Webhook delivery success", "stat", ["M-15"], "K-11", "%"),
    ]},
    {"id": "D4", "title": "Model Quality & Drift - accuracy", "audience": "model owners, AI lead",
     "refresh": "1 h", "variables": ["model", "requisition", "release"], "panels": [
        _p("D4.1", "AI-human agreement and override rate (last 200 reviews)", "timeseries", ["M-06"], "K-04, K-05", "%",
           {"red": "< 80%"}),
        _p("D4.2", "AI recommendation vs final decision", "matrix", ["M-06"],
           "sum by (ai_category, final_category) (increase(zecpath_decision_reviews_total[30d]))"),
        _p("D4.3", "Score drift (PSI): ATS, screening, technical, fit", "timeseries", ["M-09"], "K-07", "PSI",
           {"amber": "> 0.10", "red": "> 0.20"}),
        _p("D4.4", "Per-round agreement with the reviewer panel (release evaluation)", "bar", ["M-07"],
           "sum by (round) (zecpath_round_label_agreement_total{agree=\"true\"}) / sum by (round) (...)", "%"),
        _p("D4.5", "Gold-set regression per release (Day 47, 32 answers)", "stat", ["M-08"], "K-06", "ratio",
           {"red": "< 30/32"}),
        _p("D4.6", "Confidence calibration", "reliability", ["M-10", "M-06"],
           "agreement per confidence bucket vs bucket midpoint"),
        _p("D4.7", "Selection-rate ratio by group (four-fifths rule)", "bar", ["M-30"], "zecpath_selection_rate_ratio",
           "ratio", {"red": "< 0.80"}, "consented attributes only, n >= 30 per group (Day 58)"),
    ]},
    {"id": "D5", "title": "Decision Audit & Governance", "audience": "compliance, security, HR leadership",
     "refresh": "15 m", "variables": ["requisition", "reviewer role", "time range"], "panels": [
        _p("D5.1", "Audit chain: last verification, entries, checkpoints", "stat", ["M-25", "M-24"],
           "zecpath_audit_verify_ok; sum(zecpath_audit_entries_total)", thresholds={"red": "verify_ok == 0"}),
        _p("D5.2", "Decisions without an audit entry (must be 0)", "stat", ["M-22", "M-24"],
           "increase(zecpath_decisions_total[1d]) - increase(zecpath_audit_entries_total{type=\"decision.recommended\"}[1d])"),
        _p("D5.3", "Overrides: AI vs final, rule, reviewer ref, note hash", "table", ["M-06"],
           "audit log query: type=decision.reviewed and agree=false", note="no names; reviewer is a pseudonymous ref"),
        _p("D5.4", "Decision lineage by application id", "search", ["M-24"],
           "lineage(application_id): audit entries + model outputs + errors + traces"),
        _p("D5.5", "Log hygiene: redactions, schema violations, PII detector", "stat", ["M-27", "M-28", "M-29", "M-26"],
           "increase(...[1d]) per metric", thresholds={"red": "violations or PII > 0"}),
    ]},
]
DASHBOARD_RULES = [
    "aggregate counts only on D1/D2; candidate-level rows only in D5 with the auditor role (Day 55 A1-A8)",
    "rates hidden when a cell has fewer than 5 candidates; fairness ratios need n >= 30 per group",
    "every number links to its query; every error row links to a trace; every decision links to its lineage",
    "colour = state (green ok / amber watch / red act); thresholds are the SLO and alert thresholds",
    "dashboards are code (JSON in the repo, reviewed like any change); alerts link the panel that explains them",
]


def lead_times(seed=SEED):
    rng = random.Random(seed + 3)
    spec = {"parse": (0.002, 0.8), "ats": (0.02, 0.8), "screening": (38.0, 0.55), "interviews": (92.0, 0.45),
            "decision": (1.5, 0.6), "human review": (9.0, 0.7)}
    out = {}
    for k, (med, sd) in spec.items():
        xs = [med * math.exp(rng.gauss(0, sd)) for _ in range(4000)]
        out[k] = {"median_h": round(pct(xs, 50), 3), "p90_h": round(pct(xs, 90), 3)}
    return out


REQ_SHARE = {"REQ-T01": 0.24, "REQ-T02": 0.16, "REQ-T03": 0.12, "REQ-DA-01": 0.16, "REQ-T05": 0.18, "REQ-CS-02": 0.14}
REQ_FACTOR = {"REQ-T01": 1.0, "REQ-T02": 0.9, "REQ-T03": 0.85, "REQ-DA-01": 1.05, "REQ-T05": 1.1, "REQ-CS-02": 1.15}
ROUND_PASS = {"ats": 0.56, "screening": 0.71, "hr": 0.74, "technical": 0.58, "machine_test": 0.63}
FINAL_BAR = {"REQ-CS-02": 0.6}                          # share of all-rounds passers above the hiring bar (else 0.9)
# conditional pass-on rate from the previous stage (cumulative: parsed 98.5%, screened 57%, interviewed 34%)
STAGE_STEP = [("received", 1.0), ("parsed", 0.985), ("ats_scored", 0.998), ("screened", 0.58), ("interviewed", 0.60),
              ("decided", 0.97), ("reviewed", 0.96)]


def dashboard_snapshot(gw, rep, W, alerts):
    rng = random.Random(SEED + 5)
    M = gw.obs.metrics
    daily = []
    for d in range(DAYS):
        row, n = {"day": DAY_NAMES[d]}, sum(W.apps[d * 1440:(d + 1) * 1440])
        for k, r in STAGE_STEP:
            n = n if k == "received" else _binom(rng, n, r)
            row[k] = n
        daily.append(row)
    week_apps = sum(x["received"] for x in daily)
    by_req = {}
    for rq, share in REQ_SHARE.items():
        n = _binom(rng, int(week_apps * share), 0.34)
        f = REQ_FACTOR[rq]
        rounds = ["hr"] + ([] if rq == "REQ-CS-02" else ["technical", "machine_test"])
        passed = {r: 0 for r in rounds}
        sel = 0
        for _ in range(n):
            ok = True
            for r in rounds:
                p = rng.random() < min(0.95, ROUND_PASS[r] * f)
                passed[r] += p
                ok &= p
            sel += ok and rng.random() < FINAL_BAR.get(rq, 0.9)
        by_req[rq] = {"interviewed": n, **{f"{r}_pass": round(passed[r] / n, 3) for r in rounds},
                      "selected_rate": round(sel / n, 3), "title": d56.REQUISITIONS[rq]["title"]}
    cohort_rounds = {}
    for (name, lab), v in M.data.items():
        if name == "zecpath_round_outcomes_total":
            dl = dict(lab)
            cohort_rounds.setdefault(dl["round"], collections.Counter())[dl["label"]] += v
    real = {"pipeline_events": M.by("zecpath_pipeline_events_total", "type"),
            "round_outcomes": {k: dict(v) for k, v in cohort_rounds.items()},
            "decisions": M.by("zecpath_decisions_total", "category"), "rules": M.by("zecpath_decisions_total", "rule"),
            "reviews": M.by("zecpath_decision_reviews_total", "agreement"),
            "consent_routes": M.by("zecpath_consent_routes_total", "route")}
    ws = week_summary(W)
    return {"week": {"start": WEEK_START.isoformat(), "daily_funnel": daily, "lead_times_h": lead_times(),
                     "interview_success_by_requisition": by_req, "slo": ws["slo"], "hourly": ws["hourly"],
                     "agreement_week": ws["agreement_week"], "reviews": ws["reviews"],
                     "agree200_hourly": alerts["series"]["agree200"], "dead_letters": ws["dead_letters"],
                     "alerts_fired": alerts["designed"]["timeline"]},
            "instrumented_run": real,
            "d3_endpoints": [{k: e[k] for k in ("endpoint", "n", "p50_ms", "p95_ms", "slo_ms")} for e in rep["endpoints"]],
            "d5": {"audit_entries": rep["audit"]["entries"], "verify": rep["audit"]["verify"]["ok"],
                   "decisions_with_entry": rep["audit"]["decisions_with_entry"], "overrides": rep["accuracy"]["overrides"],
                   "log_hygiene": {"schema_violations": rep["logs"]["schema_violations"],
                                   "pii_detector_hits": rep["logs"]["pii_detector_hits"],
                                   "redactions": rep["logs"]["redactions"]}}}


# ---------------------------------------------------------------------------
# 10) Checks, build, CLI
# ---------------------------------------------------------------------------
def checks(gw, res, rep, alerts):
    out = []

    def c(name, ok, detail=""):
        out.append({"check": name, "ok": bool(ok), "detail": str(detail)[:200]})
    L = rep["logs"]
    c("every log record matches its stream schema", L["schema_violations"] == 0, f"{L['kept']} records")
    c("no candidate name / e-mail / phone / answer text in logs or spans", not L["sensitive_token_leaks"]
      and not L["pii_detector_hits"], f"{L['sensitive_tokens_checked']} tokens checked")
    r = Redactor()
    s = r.scrub({"detail": "mail a.b@x.com or +91 98765 43210", "resume_text": "x", "h": "Bearer eyJhbGciOi.eyJzdWIi.abc"})
    c("redaction masks e-mail, phone, token and drops denied keys", "resume_text" not in s and "@" not in s["detail"]
      and "98765" not in s["detail"] and "eyJ" not in s["h"], s)
    api_total = L["by_stream"].get("api", 0) + L["sampled_out"]
    c("one api record per request (kept + sampled out = gateway audit rows)",
      api_total == rep["requests"]["api_audit_rows"] == rep["requests"]["total"], f"{api_total}")
    must = sum(h["count"] for (n, lab), h in gw.obs.metrics.data.items() if n == "zecpath_http_request_duration_ms"
               and (dict(lab)["method"] != "GET" or dict(lab)["status_class"] in ("4xx", "5xx")))
    kept = sum(1 for r_ in gw.obs.logger.records if r_["stream"] == "api"
               and (r_["attrs"]["method"] != "GET" or r_["attrs"]["status"] >= 400))
    c("sampler keeps every write and every error; drops only fast reads", must == kept and L["sampled_out"] > 0,
      f"{kept}/{must} kept, {L['sampled_out']} fast reads sampled out")
    c("model / error / job records point at recorded spans", rep["tracing"]["records_with_known_span"].split("/")[0] ==
      rep["tracing"]["records_with_known_span"].split("/")[1], rep["tracing"]["records_with_known_span"])
    wf = rep["tracing"]["e01_interview_trace"]
    c("async interview job joins the INT-3 request trace", wf and wf[0]["name"].startswith("POST /v1/interviews")
      and any(x["name"] == "job interview.rounds" for x in wf), f"{len(wf)} spans")
    pr = res["propagation"]
    c("client traceparent is continued (same trace id)", pr["returned"] and pr["returned"][3:35] == pr["sent"][3:35], pr["returned"])
    c("instrumented decisions = Day 59 decisions (category, rule)", rep["parity"]["same"] == rep["parity"]["n"],
      f"{rep['parity']['same']}/{rep['parity']['n']}")
    a = rep["audit"]
    c("every decision and review has an audit entry", a["decisions_with_entry"].split("/")[0] == a["decisions_with_entry"].split("/")[1]
      and a["reviews_with_entry"].split("/")[0] == a["reviews_with_entry"].split("/")[1],
      f"{a['decisions_with_entry']} / {a['reviews_with_entry']}")
    c("audit chain verifies", a["verify"]["ok"], a["verify"])
    c("all tamper attacks detected", all(t["detected"] for t in a["tamper_tests"]), f"{sum(t['detected'] for t in a['tamper_tests'])}/6")
    acc = rep["accuracy"]
    panel = sum(d56.COHORT_BY_ID[k]["human"]["final"] == v["ai"] for k, v in res["reviews"].items())
    c("agreement metric = independent AI-vs-panel count", acc["agreement"] == panel ==
      gw.obs.metrics.value("zecpath_decision_reviews_total", agreement="agree"), f"{acc['agreement']}/{acc['reviews']}")
    c("error probes return the documented codes", all(p["ok"] for p in res["probes"]),
      [(p["probe"], p["status"], p["code"]) for p in res["probes"] if not p["ok"]])
    errs = [x for x in gw.obs.logger.records if x["event"] == "error.request"]
    c("one error.request record per failed request", len(errs) == sum(v for k, v in rep["requests"]["by_status_class"].items()
                                                                    if k in ("4xx", "5xx")), len(errs))
    st = [s["breaker"] for s in res["canary"]["steps"]]
    c("canary: breaker opens, fast-fails, then closes after recovery", "open" in st and st[-1] == "closed"
      and any(s["code"] == "ZE-304" for s in res["canary"]["steps"]), st)
    e = rep["endpoints"]
    c("histogram p95 within one bucket of the exact p95", all(abs(x["hist_p95_ms"] - x["p95_ms"]) <=
                                                              max(x["p95_ms"], 1) * 1.5 for x in e if x["n"] >= 5), "")
    m = MetricsRegistry()
    bad = []
    for fn in (lambda: m.inc("zecpath_unknown_total"), lambda: m.inc("zecpath_jobs_total", {"kind": "x"}),
               lambda: m.inc("zecpath_jobs_total", {"kind": "x", "outcome": "y", "application_id": "z"})):
        try:
            fn()
            bad.append("accepted")
        except (KeyError, ValueError):
            pass
    m2 = MetricsRegistry(max_series=3)
    for i in range(5):
        m2.inc("zecpath_ai_errors_total", {"service": "s", "code": f"ZE-{i}"})
    c("metric catalogue + cardinality guard enforced", not bad and m2.rejected["zecpath_ai_errors_total"] == 2, bad)
    used = {mid for d in DASHBOARDS for p in d["panels"] for mid in p["metrics"]} | \
           {mid for r_ in ALERT_RULES for mid in r_["metrics"]} | {mid for k in KPIS for mid in k["metrics"]}
    c("every dashboard / alert / KPI metric is in the catalogue", used <= set(METRIC_BY_ID), sorted(used - set(METRIC_BY_ID)))
    c("every alert has severity, owner and runbook", all(r_["severity"] in ROUTING and r_["owner"] and r_["runbook"] in RUNBOOKS
                                                         for r_ in ALERT_RULES), "")
    D, N = alerts["designed"], alerts["naive"]
    c("designed rules detect all incidents, expected rules fire, no false pages",
      D["incidents_detected"] == len(INCIDENTS) and all(i["expected_fired"] for i in D["incidents"]) and D["false_pages"] == 0,
      f"{D['incidents_detected']}/{len(INCIDENTS)} detected, false pages {D['false_pages']}")
    c("naive rules page more and falsely", N["false_pages"] > D["false_pages"] and N["pages"] > D["pages"],
      f"naive {N['pages']} pages ({N['false_pages']} false) vs designed {D['pages']}")
    lg = StructuredLogger(gw.obs, RELEASE)
    c("DEBUG records are dropped at INFO level", lg.log("api", "api.debug", "DEBUG", "gateway", "x", {}) is None, "")
    return out


def build(path=None, write=True, verbose=True):
    t0 = time.perf_counter()
    if verbose:
        print("1/5 platform (Day 60 -> Days 8-59) and warm start")
    S, patches, warm = make_system()
    gw = ObservedGateway(S)
    if verbose:
        print("2/5 instrumented cohort run (11 candidates + canary + error probes + panel reviews)")
    t1 = time.perf_counter()
    res = run_observed(gw)
    run_s = time.perf_counter() - t1
    rep = analyse_run(gw, res)
    if verbose:
        print(f"    {rep['requests']['total']} requests, {rep['logs']['kept']} log records, {rep['tracing']['spans']} spans,"
              f" {rep['audit']['entries']} audit entries ({run_s:.0f} s)")
        print("3/5 production-week simulation + alert evaluation")
    prof = profile_from_run(gw)
    W = ProductionWeek(prof).run()
    alerts = evaluate_alerts(W)
    robust = alert_robustness(prof)
    if verbose:
        print("4/5 dashboards snapshot, overhead benchmark, checks")
    snap = dashboard_snapshot(gw, rep, W, alerts)
    over = overhead_benchmark()
    chk = checks(gw, res, rep, alerts)
    D, N = alerts["designed"], alerts["naive"]
    summary = {
        "requests": rep["requests"]["total"], "log_records": rep["logs"]["kept"] + rep["logs"]["sampled_out"],
        "log_records_kept": rep["logs"]["kept"], "schema_violations": rep["logs"]["schema_violations"],
        "pii_leaks": len(rep["logs"]["sensitive_token_leaks"]) + sum(rep["logs"]["pii_detector_hits"].values()),
        "spans": rep["tracing"]["spans"], "traces": rep["tracing"]["traces"], "error_groups": len(rep["errors"]["groups"]),
        "audit_entries": rep["audit"]["entries"], "audit_verified": rep["audit"]["verify"]["ok"],
        "tamper_detected": f"{sum(t['detected'] for t in rep['audit']['tamper_tests'])}/{len(rep['audit']['tamper_tests'])}",
        "ai_human_agreement": f"{rep['accuracy']['agreement']}/{rep['accuracy']['reviews']}",
        "gold_agreement": f"{rep['accuracy']['gold']['agree']}/{rep['accuracy']['gold']['answers']}",
        "decisions_same_as_day59": f"{rep['parity']['same']}/{rep['parity']['n']}",
        "designed_alerts": {k: D[k] for k in ("incidents_detected", "pages", "tickets", "false_pages", "false_tickets")},
        "naive_alerts": {k: N[k] for k in ("incidents_detected", "pages", "tickets", "false_pages", "false_tickets")},
        "ten_week_totals": robust["totals"],
        "telemetry_us_per_request": over["api_request"]["us_per_call_best"],
        "telemetry_us_per_request_no_inline_validation": over["api_request_no_inline_validation"]["us_per_call_best"],
        "checks_passed": f"{sum(x['ok'] for x in chk)}/{len(chk)}",
    }
    doc = {
        "schema": SPEC_ID, "version": VERSION, "as_of": AS_OF, "builds_on": f"{RELEASE} via Day 60 OptimizedGateway",
        "title": "Zecpath AI - Day 61 monitoring & observability: observability plan, logging structure, dashboard design",
        "inputs": {"renamed_files_resolved": ALIASES_USED, "warm_start": warm, "model_files": gw.obs.model_days,
                   "model_versions": gw.obs.versions},
        "summary": summary,
        "observability_plan": {"objectives": OBJECTIVES, "signals": SIGNALS, "telemetry_pipeline": TELEMETRY_PIPELINE,
                               "metrics": list(METRICS.values()), "kpis": KPIS, "slos": SLOS, "alert_rules": ALERT_RULES,
                               "naive_rules": NAIVE_RULES, "routing": ROUTING, "runbooks": RUNBOOKS, "rollout": ROLLOUT},
        "logging_structure": {"streams": LOG_STREAMS, "levels": LEVEL_POLICY,
                              "envelope": [{"field": f, "type": t, "meaning": d, "example": e} for f, t, d, e in FIELDS],
                              "schemas": LOG_SCHEMAS, "redaction": {"deny_keys": sorted(DENY_KEYS), "pii_rules": PII_RULES,
                                                                    "max_string": MAX_STR},
                              "sampling": {"api_reads": 0.10, "everything_else": 1.0},
                              "examples": rep["examples"], "audit_design": {
                                  "entry_fields": list(rep["audit"]["sample_entry"]), "checkpoint_every": CHECKPOINT_EVERY,
                                  "hash": "sha256(canonical JSON of the entry without hash/sig)",
                                  "signature": "HMAC-SHA256(key[kid], hash); checkpoint = signed Merkle root of the segment",
                                  "storage": SIGNALS["audit"]["store"], "retention": LOG_STREAMS["audit"]["retention"]}},
        "monitoring_dashboards": {"dashboards": DASHBOARDS, "rules": DASHBOARD_RULES, "snapshot": snap},
        "instrumented_run": {k: v for k, v in rep.items() if k != "examples"},
        "production_week": {"assumptions": {"traffic": TRAFFIC, "reach": REACH, "baseline": BASELINE,
                                            "profile_from_run": prof},
                            "incidents": INCIDENTS, "summary": {k: v for k, v in week_summary(W).items() if k != "hourly"}},
        "alert_evaluation": {"designed": D, "naive": N, "robustness_10_weeks": robust},
        "telemetry_overhead": over,
        "checks": chk,
        "build_seconds": round(time.perf_counter() - t0, 1),
    }
    if write:
        path = path or os.path.join(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "ai_platform_data", "day_61"), OUT_FILE)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(doc, f, indent=1, ensure_ascii=False, default=str)
        if verbose:
            print("5/5 wrote", path)
    patches.uninstall()
    return doc, gw


def write_logs(gw, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    obs = gw.obs
    for s in STREAMS:
        with open(os.path.join(out_dir, f"{s}.jsonl"), "w", encoding="utf-8") as f:
            for r in obs.logger.records:
                if r["stream"] == s:
                    f.write(canon(r) + "\n")
    with open(os.path.join(out_dir, "spans.jsonl"), "w", encoding="utf-8") as f:
        for s in obs.tracer.spans:
            f.write(canon(s.to_dict()) + "\n")
    with open(os.path.join(out_dir, "decision_audit.jsonl"), "w", encoding="utf-8") as f:
        for e in obs.audit.entries:
            f.write(canon(e) + "\n")
    with open(os.path.join(out_dir, "metrics.prom"), "w", encoding="utf-8") as f:
        f.write(obs.metrics.render())
    return sorted(os.listdir(out_dir))


def main(argv=None):
    ap = argparse.ArgumentParser(description="Day 61 - AI monitoring & observability (Zecpath AI)")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--logs", metavar="DIR")
    ap.add_argument("--explain", metavar="CANDIDATE")
    ap.add_argument("--alerts", action="store_true")
    ap.add_argument("--dashboard", metavar="ID")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--out", metavar="FILE")
    a = ap.parse_args(argv)
    if _SETUP_ERROR:
        print("setup error:", _SETUP_ERROR)
        return 2
    try:
        if a.alerts:
            W = ProductionWeek().run()
            ev = evaluate_alerts(W)
            for name in ("designed", "naive"):
                x = ev[name]
                print(f"{name:9s} detected {x['incidents_detected']}/{len(INCIDENTS)}  pages {x['pages']} "
                      f"(false {x['false_pages']})  tickets {x['tickets']} (false {x['false_tickets']})")
            for i in ev["designed"]["incidents"]:
                print(f"  {i['incident']} {i['start_at']}  {i['first_rule']}  MTTD {i['mttd_min']} min  {i['title']}")
            return 0
        if a.dashboard:
            path = a.out or os.path.join(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "ai_platform_data", "day_61"), OUT_FILE)
            d = next((x for x in DASHBOARDS if x["id"] == a.dashboard.upper()), None)
            if d is None:
                print("dashboards:", ", ".join(x["id"] for x in DASHBOARDS))
                return 1
            print(f"{d['id']} {d['title']}  [{d['audience']}; refresh {d['refresh']}]")
            for p in d["panels"]:
                print(f"  {p['id']:5s} {p['viz']:13s} {p['title']}\n        {p['query'][:110]}")
            if os.path.isfile(path):
                with open(path, encoding="utf-8") as f:
                    snap = json.load(f)["monitoring_dashboards"]["snapshot"]
                key = {"D1": "daily_funnel", "D2": "interview_success_by_requisition", "D3": "slo"}.get(d["id"])
                if key:
                    print(json.dumps(snap["week"][key], indent=1)[:2000])
                elif d["id"] == "D5":
                    print(json.dumps(snap["d5"], indent=1)[:2000])
            return 0
        if a.selftest:
            doc, _ = build(write=False, verbose=False)
            for x in doc["checks"]:
                print(f"  [{'PASS' if x['ok'] else 'FAIL'}] {x['check']}  {x['detail'][:120]}")
            ok = all(x["ok"] for x in doc["checks"])
            print(f"self-test: {sum(x['ok'] for x in doc['checks'])}/{len(doc['checks'])} passed")
            return 0 if ok else 1
        if a.run or a.logs or a.explain:
            S, patches, _ = make_system()
            gw = ObservedGateway(S)
            res = run_observed(gw)
            if a.explain:
                row = res["rows"].get(a.explain.upper())
                if not row:
                    print("unknown candidate; use E01-E11")
                    return 1
                print(json.dumps(gw.obs.lineage(row["application_id"]), indent=1, default=str))
                return 0
            obs = gw.obs
            print(f"requests {sum(len(v) for v in gw.latency.values())}, log records {len(obs.logger.records)}"
                  f" (+{obs.logger.dropped.get('sampled_out', 0)} sampled out), spans {len(obs.tracer.spans)},"
                  f" audit entries {len(obs.audit.entries)}")
            print(dict(collections.Counter(r["event"] for r in obs.logger.records)))
            if a.logs:
                print("wrote", write_logs(gw, a.logs), "to", a.logs)
            return 0
        doc, _ = build(a.out)
        for k, v in doc["summary"].items():
            print(f"  {k}: {v}")
        return 0 if all(x["ok"] for x in doc["checks"]) else 1
    except SetupError as e:
        print("setup error:", e)
        return 2


if __name__ == "__main__":
    sys.exit(main())
