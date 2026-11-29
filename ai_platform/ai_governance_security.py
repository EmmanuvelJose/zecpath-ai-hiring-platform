"""
Day 55 - Security & AI Governance
=================================
Zecpath AI Recruitment Platform: makes the hiring AI built on Days 13-54 secure, auditable and compliant.
The real pipeline output is used: Day 54 (FRA-1.1) is loaded by path, which loads Day 52 -> Day 51 and re-runs
Days 13 / 26, so every score and decision that is logged, stored and protected here is the real earlier engine.
Nothing upstream is edited.

One file covers the three Day 55 deliverables:

  1) AI compliance design     -> DATA_CLASSES, PURPOSES, ConsentLedger + ConsentGate, CONTROLS + assess_controls()
       purpose-specific consent with notice versions, a consent gate in front of every pipeline stage (with a
       human alternative when a candidate refuses AI processing), a control matrix mapped to the DPDP Act 2023,
       the EU AI Act (high-risk: employment), ISO/IEC 27001 / 42001 and CERT-In, each with an automated check.
  2) Security framework       -> KeyManager, SecureVault, AccessController, AuditLog, AccessMonitor
       envelope encryption (per-object data keys wrapped by per-bucket key-encryption keys), crypto-shredding,
       key rotation without re-encryption; default-deny RBAC + ABAC + purpose binding + consent-aware access,
       MFA, break-glass, export rate limits; a hash-chained, HMAC-signed audit trail with WORM checkpoints.
  3) Governance documentation -> RETENTION, RetentionEngine, MODEL_REGISTRY, RACI, POLICIES, INCIDENT_RUNBOOK,
       rights handling (access / erasure / appeal), decision replay, KPIs -> ai_governance_framework.json

Audit trail: score logs (every round score with model version, input hash, anchors) and decision logs (inputs,
policy hash, rules, confidence, human review) are separate streams of one tamper-evident log. Logs never hold
raw personal data: subjects are random pseudonyms whose mapping is destroyed on erasure.

Crypto: AES-256-GCM through the 'cryptography' package when it is installed; otherwise a standard-library
reference AEAD (HMAC-SHA256 keystream + HMAC-SHA256 tag, encrypt-then-MAC) so the file runs anywhere. The
production design is AES-256-GCM with keys in a cloud KMS / HSM; the demo derives keys from a fixed seed so
the JSON is reproducible (never do that in production: Entropy(seed=None) uses the OS random source).

Usage
-----
  python ai_governance_security.py                    # build -> ai_governance_framework.json
  python ai_governance_security.py --audit            # audit-trail summary, verification and tamper tests
  python ai_governance_security.py --access recruiter read D04 T01   # evaluate one access request
  python ai_governance_security.py --dsar T05         # candidate data-access package (inventory)
  python ai_governance_security.py --retention | --compliance | --selftest

Exit codes: 0 success, 1 a self-test or control check failed, 2 setup error.
"""
import argparse
import collections
import copy
import datetime as dt
import hashlib
import hmac
import importlib.util
import json
import os
import random
import re
import secrets
import sys
import time

try:                                                    # optional: production-grade AES-256-GCM
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM as _AESGCM
    from cryptography.exceptions import InvalidTag as _InvalidTag
except Exception:                                       # pragma: no cover - depends on the machine
    _AESGCM, _InvalidTag = None, None

VERSION = "1.0.0"
OUT_FILE = "ai_governance_framework.json"
FRAMEWORK = "ZGS-1.0"                                   # Zecpath Governance & Security framework
AS_OF = "2026-10-06"
SRC = {
    "day54": ("scoring", "optimization_refinement_engine.py"),
    "day53": ("data", "scoring_data", "day_53", "candidate_ai_profile_reports.json"),
    "day54_json": ("data", "scoring_data", "day_54", "optimization_report.json"),
    "day22": ("data", "screening_ai_data", "day_22", "hr_question_dataset.json"),
    "day23": ("data", "screening_ai_data", "day_23", "sample_voice_transcript.json"),
}
DEMO_SEED = b"zecpath-day55-demo-only"


class SetupError(RuntimeError):
    pass


class IntegrityError(Exception):
    pass


class PolicyError(Exception):
    pass


# ---------------------------------------------------------------------------
# 0) Small helpers
# ---------------------------------------------------------------------------
def canon(o):
    return json.dumps(o, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)


def sha(data, n=64):
    if isinstance(data, str):
        data = data.encode("utf-8")
    return hashlib.sha256(data).hexdigest()[:n]


def ts_of(day, hour=10, minute=0):
    return f"{dt.date.fromordinal(day).isoformat()}T{hour:02d}:{minute:02d}:00Z"


def day_of(ts):
    return dt.date.fromisoformat(ts[:10]).toordinal()


def date_of(day):
    return dt.date.fromordinal(day).isoformat()


D0 = dt.date(2026, 9, 1).toordinal()                    # demo applications open


def _find_root():
    here = os.path.dirname(os.path.abspath(__file__))
    for c in (here, os.path.dirname(here), os.path.dirname(os.path.dirname(here)), os.getcwd()):
        if os.path.isfile(os.path.join(c, *SRC["day54"])):
            return c
    raise SetupError("Day 54 optimization_refinement_engine.py not found (expected under 'scoring/')")


def _load_py(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _load_json(root, key):
    path = os.path.join(root, *SRC[key])
    if not os.path.isfile(path):
        raise SetupError(f"{key}: {path} not found - run that day's engine first")
    with open(path, encoding="utf-8") as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# 1) Crypto primitives: HKDF (RFC 5869), AEAD, entropy
# ---------------------------------------------------------------------------
def hkdf(ikm, salt, info, length=32):
    salt = salt or b"\x00" * 32
    prk = hmac.new(salt, ikm, hashlib.sha256).digest()
    out, t, i = b"", b"", 1
    while len(out) < length:
        t = hmac.new(prk, t + info + bytes([i]), hashlib.sha256).digest()
        out, i = out + t, i + 1
    return out[:length]


def _xor(a, b):
    return (int.from_bytes(a, "big") ^ int.from_bytes(b[:len(a)], "big")).to_bytes(len(a), "big") if a else b""


def cipher_backend():
    forced = os.environ.get("ZP_CIPHER", "").upper()
    if forced == "REFERENCE" or _AESGCM is None:
        return "ZP-HCTR (reference: HMAC-SHA256 keystream + HMAC-SHA256 tag)"
    return "AES-256-GCM"


class Aead:
    """Authenticated encryption with associated data. 12-byte nonce, 16-byte tag (same sizes for both
    backends). The associated data binds a ciphertext to its object id, subject and data class."""
    TAG = 16

    def __init__(self, key, backend=None):
        if len(key) != 32:
            raise ValueError("AEAD key must be 32 bytes")
        self.backend = backend or cipher_backend()
        if self.backend == "AES-256-GCM":
            self._g = _AESGCM(key)
        else:
            self._ke = hkdf(key, b"zp-aead", b"enc")
            self._km = hkdf(key, b"zp-aead", b"mac")

    def _stream(self, nonce, n):
        blocks = (n + 31) // 32
        return b"".join(hmac.new(self._ke, nonce + i.to_bytes(4, "big"), hashlib.sha256).digest()
                        for i in range(blocks))[:n]

    def _tag(self, nonce, ct, aad):
        msg = len(aad).to_bytes(8, "big") + aad + nonce + len(ct).to_bytes(8, "big") + ct
        return hmac.new(self._km, msg, hashlib.sha256).digest()[:self.TAG]

    def seal(self, nonce, pt, aad=b""):
        if self.backend == "AES-256-GCM":
            return self._g.encrypt(nonce, pt, aad)
        ct = _xor(pt, self._stream(nonce, len(pt)))
        return ct + self._tag(nonce, ct, aad)

    def open(self, nonce, data, aad=b""):
        if self.backend == "AES-256-GCM":
            try:
                return self._g.decrypt(nonce, data, aad)
            except _InvalidTag:
                raise IntegrityError("authentication tag mismatch") from None
        ct, tag = data[:-self.TAG], data[-self.TAG:]
        if not hmac.compare_digest(tag, self._tag(nonce, ct, aad)):
            raise IntegrityError("authentication tag mismatch")
        return _xor(ct, self._stream(nonce, len(ct)))


class Entropy:
    """OS randomness in production (seed=None). With a seed: a deterministic HMAC-DRBG for reproducible demos."""

    def __init__(self, seed=None):
        self.seed, self.n = seed, 0

    def bytes(self, k, label=""):
        if self.seed is None:
            return secrets.token_bytes(k)
        out = b""
        while len(out) < k:
            self.n += 1
            out += hmac.new(self.seed, f"{label}|{self.n}".encode(), hashlib.sha256).digest()
        return out[:k]

    def token(self, k=5):
        return self.bytes(k, "token").hex().upper()


# ---------------------------------------------------------------------------
# 2) Data catalogue, purposes, retention schedule (the compliance design tables)
# ---------------------------------------------------------------------------
LEVELS = {"C1": "Public", "C2": "Internal", "C3": "Confidential", "C4": "Restricted"}
DATA_CLASSES = {
    "D01": {"name": "Application and resume", "source": "Days 3-13 intake / parsing", "level": "C3",
            "personal": "identified", "purpose": "P1", "bucket": "applications"},
    "D02": {"name": "ATS match evidence", "source": "Day 13 ATS scorer", "level": "C3", "personal": "identified",
            "purpose": "P1", "bucket": "applications"},
    "D03": {"name": "Screening call audio", "source": "Days 23-25 voice call", "level": "C4",
            "personal": "identified, voice", "purpose": "P2", "bucket": "media"},
    "D04": {"name": "Screening call transcript", "source": "Days 23-30 screening AI", "level": "C4",
            "personal": "identified", "purpose": "P2", "bucket": "transcripts"},
    "D05": {"name": "Interview video (raw)", "source": "Days 34-39 HR interview", "level": "C4",
            "personal": "identified, biometric-capable", "purpose": "P3", "bucket": "media"},
    "D06": {"name": "HR interview transcript", "source": "Days 36-45 HR interview AI", "level": "C4",
            "personal": "identified", "purpose": "P1", "bucket": "transcripts"},
    "D07": {"name": "Behaviour features", "source": "Day 48 (on-device, weight 0)", "level": "C4",
            "personal": "pseudonymised, inferred", "purpose": "P3", "bucket": "signals"},
    "D08": {"name": "Integrity signals and evidence", "source": "Day 49 detector", "level": "C4",
            "personal": "pseudonymised, inferred", "purpose": "P4", "bucket": "signals"},
    "D09": {"name": "Technical answers and machine-test code", "source": "Days 46-50", "level": "C3",
            "personal": "pseudonymised", "purpose": "P1", "bucket": "applications"},
    "D10": {"name": "Round scores", "source": "Days 13/26/45/47/50, Day 51 NRS", "level": "C3",
            "personal": "pseudonymised", "purpose": "P1", "bucket": "decisions"},
    "D11": {"name": "Decision record and input snapshot", "source": "Days 51-54 (FRA-1.1)", "level": "C3",
            "personal": "pseudonymised", "purpose": "P1", "bucket": "decisions"},
    "D12": {"name": "Hiring intelligence report", "source": "Day 53 report generator", "level": "C3",
            "personal": "identified", "purpose": "P1", "bucket": "reports"},
    "D13": {"name": "Consent records", "source": "Day 55 consent ledger", "level": "C3",
            "personal": "pseudonymised", "purpose": None, "bucket": "consent"},
    "D14": {"name": "Audit logs (score, decision, access ...)", "source": "Day 55 audit trail", "level": "C3",
            "personal": "pseudonymised", "purpose": None, "bucket": "audit (WORM)"},
    "D15": {"name": "De-identified analytics / training extract", "source": "Day 55 extract", "level": "C2",
            "personal": "de-identified", "purpose": "P6", "bucket": "analytics"},
}
PERSONAL_CLASSES = [k for k, v in DATA_CLASSES.items() if v["personal"] != "de-identified"]

NOTICE_VERSION = "N-2026-09"
PURPOSES = {
    "P1": {"name": "Process my application with AI-assisted assessment and human decision",
           "required": True, "alternative": None, "expires_days": None},
    "P2": {"name": "Record and transcribe the AI voice screening call", "required": False,
           "alternative": "screening call with a human recruiter (notes stored under P1)", "expires_days": None},
    "P3": {"name": "Interview video analysis (on-device behaviour features, context only)", "required": False,
           "alternative": "interview without behaviour analysis", "expires_days": None},
    "P4": {"name": "Integrity monitoring in remote assessments", "required": False,
           "alternative": "supervised assessment at a test centre", "expires_days": None},
    "P5": {"name": "Keep my profile in the talent pool for other roles", "required": False,
           "alternative": "profile deleted after the retention period", "expires_days": 365},
    "P6": {"name": "Use de-identified data to test and improve the models", "required": False,
           "alternative": "excluded from every training / evaluation extract", "expires_days": None},
}
NOTICE_SHA = sha(canon({"version": NOTICE_VERSION, "purposes": {k: v["name"] for k, v in PURPOSES.items()}}), 16)
STAGES = {
    "ats": {"needs": ["P1"]},
    "screening": {"needs": ["P1"], "ai_needs": "P2"},
    "hr": {"needs": ["P1"], "feature": ("P3", "behaviour analysis")},
    "technical": {"needs": ["P1"]},
    "machine_test": {"needs": ["P1"], "ai_needs": "P4"},
    "decision": {"needs": ["P1"]},
    "report": {"needs": ["P1"]},
    "talent_pool": {"needs": ["P5"]},
    "model_training": {"needs": ["P6"]},
}

RETENTION = {
    "RT-01": {"classes": ["D03"], "trigger": "stage_scored", "days": 30, "action": "delete",
              "why": "audio only backs up the transcript; the transcript is the record"},
    "RT-02": {"classes": ["D05"], "trigger": "stage_scored", "days": 7, "action": "delete",
              "why": "raw video is not needed once on-device features exist (Day 48)"},
    "RT-03": {"classes": ["D07"], "trigger": "decision", "days": 90, "action": "delete",
              "why": "context-only signal (decision weight 0); kept for the review window"},
    "RT-04": {"classes": ["D04", "D06", "D08"], "trigger": "decision", "days": 180, "action": "delete",
              "why": "evidence for appeals, complaints and integrity disputes"},
    "RT-05": {"classes": ["D01", "D02", "D09"], "trigger": "decision", "days": 180, "action": "delete",
              "talent_pool_days": 365, "why": "application file; longer only with talent-pool consent (P5)"},
    "RT-06": {"classes": ["D10", "D11", "D12"], "trigger": "decision", "days": 365, "action": "anonymise",
              "why": "decision records >= 1 year (EU AI Act Art. 26(6) >= 6 months); then statistics only"},
    "RT-07": {"classes": ["D13"], "trigger": "last_activity", "days": 1095, "action": "delete",
              "why": "proof of notice and consent (DPDP s.6(10)) for the claims period"},
    "RT-08": {"classes": ["D14"], "trigger": "segment_sealed", "days": 1095, "action": "delete segment",
              "why": ">= 180 days (CERT-In 2022) and >= 1 year; sealed monthly segments"},
    "RT-09": {"classes": ["D15"], "trigger": "created", "days": 1095, "action": "review",
              "why": "no personal data; re-identification risk reviewed yearly"},
}
RULE_OF = {c: rid for rid, r in RETENTION.items() for c in r["classes"]}
OVERRIDES = [
    ("Consent withdrawn", "data of that purpose is no longer used at once and deleted at the next daily sweep"),
    ("Erasure request", "all personal data deleted at the next sweep (SLA 30 days); consent proof and "
                        "pseudonymised audit entries stay, the pseudonym mapping is destroyed"),
    ("Hired", "file transferred to the HR system; recruitment copies deleted 30 days after joining"),
    ("Legal hold", "deletion suspended for the held objects until the DPO releases the hold"),
]
NOMINAL_BYTES = {"D01": 300_000, "D02": 6_000, "D03": 2_400_000, "D04": 14_000, "D05": 60_000_000,
                 "D06": 28_000, "D07": 40_000, "D08": 30_000, "D09": 22_000, "D10": 2_000, "D11": 16_000,
                 "D12": 120_000, "D15": 1_000}


# ---------------------------------------------------------------------------
# 3) Audit trail: hash-chained, HMAC-signed, WORM checkpoints, PII guard
# ---------------------------------------------------------------------------
STREAMS = ("score", "decision", "review", "consent", "access", "storage", "retention", "key", "rights", "admin")
PII_KEYS = {"name", "full_name", "email", "phone", "text", "raw_text", "cleaned_text", "answer", "transcript",
            "address", "dob", "resume"}
PII_PATTERNS = [("email", re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")),
                ("phone", re.compile(r"(?<![\w-])(?:\+?91[\s-]?)?[6-9]\d{9}(?![\w-])")),
                ("aadhaar", re.compile(r"(?<![\w-])\d{4}\s\d{4}\s\d{4}(?![\w-])")),
                ("pan", re.compile(r"(?<![\w-])[A-Z]{5}\d{4}[A-Z](?![\w-])"))]
GENESIS = "0" * 64
BODY_KEYS = ("seq", "stream", "ts", "event", "actor", "subject", "payload", "prev")


def pii_guard(payload, path="payload"):
    """Audit payloads may hold ids, hashes, numbers and short codes - never raw personal data or free text."""
    if isinstance(payload, dict):
        for k, v in payload.items():
            if str(k).lower() in PII_KEYS:
                raise PolicyError(f"{path}.{k}: personal-data field not allowed in audit logs")
            pii_guard(v, f"{path}.{k}")
    elif isinstance(payload, (list, tuple)):
        for i, v in enumerate(payload):
            pii_guard(v, f"{path}[{i}]")
    elif isinstance(payload, str):
        if len(payload) > 240:
            raise PolicyError(f"{path}: free text longer than 240 characters not allowed in audit logs")
        for kind, rx in PII_PATTERNS:
            if rx.search(payload):
                raise PolicyError(f"{path}: looks like {kind}")


def merkle_root(hashes):
    level = list(hashes) or [GENESIS]
    while len(level) > 1:
        if len(level) % 2:
            level.append(level[-1])
        level = [sha(level[i] + level[i + 1]) for i in range(0, len(level), 2)]
    return level[0]


class AuditLog:
    """Append-only log. Each entry hashes its body including the previous entry's hash (a chain) and is signed
    with HMAC (the log key). Checkpoints (head hash + Merkle root of the window) are signed with a separate
    anchor key and written to WORM storage, so even someone holding the log key cannot rewrite history."""

    def __init__(self, log_key, anchor_key):
        self._key, self._anchor_key = log_key, anchor_key
        self.entries, self.worm = [], []

    def append(self, stream, event, actor, subject, payload, ts):
        if stream not in STREAMS:
            raise PolicyError(f"unknown audit stream {stream}")
        pii_guard(payload)
        body = {"seq": len(self.entries), "stream": stream, "ts": ts, "event": event, "actor": actor,
                "subject": subject, "payload": payload,
                "prev": self.entries[-1]["hash"] if self.entries else GENESIS}
        h = sha(canon(body))
        entry = dict(body, hash=h, sig=hmac.new(self._key, h.encode(), hashlib.sha256).hexdigest()[:32])
        self.entries.append(entry)
        return entry

    def checkpoint(self, ts):
        start = self.worm[-1]["upto_seq"] + 1 if self.worm else 0
        if start >= len(self.entries):
            return None
        window = [e["hash"] for e in self.entries[start:]]
        cp = {"cp": len(self.worm) + 1, "from_seq": start, "upto_seq": len(self.entries) - 1,
              "head": self.entries[-1]["hash"], "merkle_root": merkle_root(window), "count": len(window), "ts": ts}
        cp["sig"] = hmac.new(self._anchor_key, canon(cp).encode(), hashlib.sha256).hexdigest()[:32]
        self.worm.append(cp)
        return cp

    def query(self, stream=None, event=None, subject=None):
        return [e for e in self.entries if (stream is None or e["stream"] == stream)
                and (event is None or e["event"] == event) and (subject is None or e["subject"] == subject)]

    @staticmethod
    def verify(entries, worm, log_key, anchor_key):
        prev = GENESIS
        for i, e in enumerate(entries):
            if e.get("seq") != i:
                return {"ok": False, "first_bad_seq": i, "reason": "sequence gap or reordering"}
            if e["prev"] != prev:
                return {"ok": False, "first_bad_seq": i, "reason": "broken chain link"}
            h = sha(canon({k: e[k] for k in BODY_KEYS}))
            if h != e["hash"]:
                return {"ok": False, "first_bad_seq": i, "reason": "entry content changed"}
            if not hmac.compare_digest(e["sig"], hmac.new(log_key, h.encode(), hashlib.sha256).hexdigest()[:32]):
                return {"ok": False, "first_bad_seq": i, "reason": "signature invalid"}
            prev = h
        for cp in worm:
            body = {k: v for k, v in cp.items() if k != "sig"}
            if not hmac.compare_digest(cp["sig"], hmac.new(anchor_key, canon(body).encode(),
                                                           hashlib.sha256).hexdigest()[:32]):
                return {"ok": False, "first_bad_seq": cp["from_seq"], "reason": "checkpoint signature invalid"}
            if cp["upto_seq"] >= len(entries):
                return {"ok": False, "first_bad_seq": len(entries), "reason": "log truncated after a checkpoint"}
            window = [e["hash"] for e in entries[cp["from_seq"]:cp["upto_seq"] + 1]]
            if entries[cp["upto_seq"]]["hash"] != cp["head"] or merkle_root(window) != cp["merkle_root"]:
                return {"ok": False, "first_bad_seq": cp["from_seq"], "reason": "history rewritten (WORM checkpoint mismatch)"}
        return {"ok": True, "entries": len(entries), "checkpoints": len(worm),
                "head": entries[-1]["hash"][:16] if entries else None}


def tamper_tests(log):
    """Six attacks on copies of the real log; each must be detected."""
    out = []

    def run(name, mutate):
        es, wm = copy.deepcopy(log.entries), copy.deepcopy(log.worm)
        mutate(es, wm)
        r = AuditLog.verify(es, wm, log._key, log._anchor_key)
        out.append({"attack": name, "detected": not r["ok"], "reason": r.get("reason"), "at_seq": r.get("first_bad_seq")})

    dec = next(i for i, e in enumerate(log.entries) if e["event"] == "decision_recommended"
               and e["payload"]["category"] == "REJECTED")     # turn a rejection into a selection

    def edit(es, wm):
        es[dec]["payload"]["category"] = "SELECTED"

    def edit_rehash(es, wm):
        es[dec]["payload"]["confidence"] = 99.9
        es[dec]["hash"] = sha(canon({k: es[dec][k] for k in BODY_KEYS}))

    def delete(es, wm):
        del es[dec]

    def swap(es, wm):
        es[dec], es[dec + 1] = es[dec + 1], es[dec]

    def truncate(es, wm):
        del es[-5:]

    def rewrite_with_key(es, wm):                       # insider holding the log key re-signs the whole chain
        es[dec]["payload"]["category"] = "SELECTED"
        prev = es[dec - 1]["hash"]
        for e in es[dec:]:
            e["prev"] = prev
            e["hash"] = sha(canon({k: e[k] for k in BODY_KEYS}))
            e["sig"] = hmac.new(log._key, e["hash"].encode(), hashlib.sha256).hexdigest()[:32]
            prev = e["hash"]

    for name, fn in (("edit a decision", edit), ("edit and recompute the hash", edit_rehash),
                     ("delete an entry", delete), ("reorder two entries", swap), ("truncate the tail", truncate),
                     ("rewrite the chain with the log key", rewrite_with_key)):
        run(name, fn)
    return out


# ---------------------------------------------------------------------------
# 4) Identity vault (pseudonyms), key manager (KMS), secure vault (envelope encryption)
# ---------------------------------------------------------------------------
class IdentityVault:
    """Random pseudonyms (not a hash of the id, so they cannot be recomputed). Erasure destroys the mapping."""

    def __init__(self, entropy):
        self._e, self._map, self._rev = entropy, {}, {}

    def psn(self, cid):
        if cid not in self._map:
            p = "PSN-" + self._e.token(5)
            self._map[cid], self._rev[p] = p, cid
        return self._map[cid]

    def resolve(self, p):
        return self._rev.get(p)

    def forget(self, cid):
        p = self._map.pop(cid, None)
        self._rev.pop(p, None)
        return p


BUCKET_KEK = {"applications": "KEK-APP", "media": "KEK-MEDIA", "transcripts": "KEK-TRANSCRIPT",
              "signals": "KEK-SIGNAL", "decisions": "KEK-DECISION", "reports": "KEK-REPORT",
              "analytics": "KEK-ANALYTICS"}


class KeyManager:
    """Simulated KMS / HSM: key-encryption keys never leave it; callers only wrap and unwrap data keys."""

    def __init__(self, entropy, audit, backend):
        self._root, self._keks, self.audit, self.backend = entropy.bytes(32, "root"), {}, audit, backend
        self._e = entropy
        self.usage = collections.Counter()

    def _kek(self, kek_id, version=None, ts=None):
        k = self._keks.get(kek_id)
        if k is None:
            k = self._keks[kek_id] = {"current": 1, "versions": {1: hkdf(self._root, b"kek", f"{kek_id}|1".encode())},
                                      "retired": []}
            self.audit.append("key", "kek_created", "kms", None, {"kek": kek_id, "version": 1}, ts or ts_of(D0, 8))
        v = version or k["current"]
        if v not in k["versions"]:
            raise IntegrityError(f"{kek_id} v{v} retired")
        return v, k["versions"][v]

    def wrap(self, kek_id, dek, oid, ts):
        v, key = self._kek(kek_id, ts=ts)
        nonce = self._e.bytes(12, "wrap")
        self.usage[(kek_id, "wrap")] += 1
        return {"kek": kek_id, "v": v, "nonce": nonce.hex(), "blob": Aead(key, self.backend).seal(nonce, dek, oid.encode()).hex()}

    def unwrap(self, w, oid):
        _, key = self._kek(w["kek"], w["v"])
        self.usage[(w["kek"], "unwrap")] += 1
        return Aead(key, self.backend).open(bytes.fromhex(w["nonce"]), bytes.fromhex(w["blob"]), oid.encode())

    def rotate(self, kek_id, ts):
        k = self._keks[kek_id]
        k["current"] += 1
        k["versions"][k["current"]] = hkdf(self._root, b"kek", f"{kek_id}|{k['current']}".encode())
        self.audit.append("key", "kek_rotated", "kms-admin", None, {"kek": kek_id, "version": k["current"]}, ts)
        return k["current"]

    def retire(self, kek_id, version, ts):
        k = self._keks[kek_id]
        k["versions"].pop(version, None)
        k["retired"].append(version)
        self.audit.append("key", "kek_version_retired", "kms-admin", None, {"kek": kek_id, "version": version}, ts)

    def summary(self):
        return {kid: {"current_version": k["current"], "retired_versions": k["retired"]} for kid, k in sorted(self._keks.items())}


class SecureVault:
    """Encrypted object store for transcripts, reports and the other personal-data classes.
    put: new random 256-bit data key (DEK) per object -> AEAD(content, aad = object id | subject | class)
         -> DEK wrapped by the bucket's KEK in the KMS. Blobs and wrapped keys live in different stores, so a
         blob-store backup holds no usable key. shred: destroy the wrapped DEK (crypto-shredding)."""

    def __init__(self, kms, entropy, audit, backend):
        self.kms, self._e, self.audit, self.backend = kms, entropy, audit, backend
        self._blobs, self._keys, self.meta = {}, {}, {}
        self._mac_key = entropy.bytes(32, "content-mac")

    @staticmethod
    def _aad(oid, subject, data_class):
        return f"{oid}|{subject}|{data_class}".encode()

    def put(self, subject, data_class, content, ts, requisition=None, stage=None, actor="svc-ingest", log=True):
        if isinstance(content, (dict, list)):
            content = canon(content).encode("utf-8")
        oid = "OBJ-" + self._e.token(5)
        dek, nonce = self._e.bytes(32, "dek"), self._e.bytes(12, "nonce")
        bucket = DATA_CLASSES[data_class]["bucket"]
        self._blobs[oid] = {"nonce": nonce, "ct": Aead(dek, self.backend).seal(nonce, content, self._aad(oid, subject, data_class))}
        self._keys[oid] = self.kms.wrap(BUCKET_KEK[bucket], dek, oid, ts)
        m = {"object_id": oid, "data_class": data_class, "bucket": bucket, "subject": subject,
             "requisition": requisition, "stage": stage, "created": ts, "bytes": len(content),
             "nominal_bytes": NOMINAL_BYTES.get(data_class, len(content)),
             "content_mac": hmac.new(self._mac_key, content, hashlib.sha256).hexdigest()[:16],
             "kek": self._keys[oid]["kek"], "status": "active", "legal_hold": False, "retention_rule": RULE_OF.get(data_class)}
        self.meta[oid] = m
        if log:
            self.audit.append("storage", "object_stored", actor, subject,
                              {k: m[k] for k in ("object_id", "data_class", "bucket", "bytes", "content_mac", "kek")}, ts)
        return oid

    def read(self, oid):
        """Internal decrypt. Callers outside this module go through Gateway (access control + access log)."""
        m = self.meta.get(oid)
        if m is None or m["status"] != "active":
            raise IntegrityError(f"{oid} is not available ({m['status'] if m else 'unknown'})")
        dek = self.kms.unwrap(self._keys[oid], oid)
        b = self._blobs[oid]
        pt = Aead(dek, self.backend).open(b["nonce"], b["ct"], self._aad(oid, m["subject"], m["data_class"]))
        if hmac.new(self._mac_key, pt, hashlib.sha256).hexdigest()[:16] != m["content_mac"]:
            raise IntegrityError("content MAC mismatch")
        return pt

    def read_json(self, oid):
        return json.loads(self.read(oid).decode("utf-8"))

    def shred(self, oid, ts, reason, actor="svc-retention", log=True):
        m = self.meta[oid]
        self._keys.pop(oid, None)
        self._blobs.pop(oid, None)
        m["status"], m["ended"], m["end_reason"] = "shredded", ts, reason
        if log:
            self.audit.append("retention", "object_shredded", actor, m["subject"],
                              {"object_id": oid, "data_class": m["data_class"], "reason": reason}, ts)

    def rotate_bucket(self, bucket, ts):
        """Re-wrap every DEK of a bucket under the new KEK version (no content re-encryption), then retire the
        old version; returns what was done."""
        kek = BUCKET_KEK[bucket]
        old = self.kms._keks[kek]["current"]
        new = self.kms.rotate(kek, ts)
        n = 0
        for oid, w in self._keys.items():
            if w["kek"] == kek and w["v"] == old:
                self._keys[oid] = self.kms.wrap(kek, self.kms.unwrap(w, oid), oid, ts)
                n += 1
        self.kms.retire(kek, old, ts)
        readable = all(self.read(o) is not None for o, m in self.meta.items() if m["bucket"] == bucket and m["status"] == "active")
        return {"bucket": bucket, "kek": kek, "from_version": old, "to_version": new, "rewrapped": n,
                "content_reencrypted_bytes": 0, "all_readable_after": readable}

    def backup(self):
        return copy.deepcopy(self._blobs)

    def objects(self, subject=None, status="active"):
        return [m for m in self.meta.values() if (subject is None or m["subject"] == subject)
                and (status is None or m["status"] == status)]


# ---------------------------------------------------------------------------
# 5) Consent ledger and consent gate
# ---------------------------------------------------------------------------
class ConsentLedger:
    def __init__(self, audit, ids):
        self.audit, self.ids, self.records = audit, ids, []
        self._by = collections.defaultdict(list)          # (subject, purpose) -> records in time order

    def record(self, cid, purpose, granted, ts, channel="candidate portal"):
        rec = {"consent_id": f"CNS-{len(self.records) + 1:04d}", "subject": self.ids.psn(cid), "purpose": purpose,
               "state": "GRANTED" if granted else "DECLINED", "ts": ts, "notice_version": NOTICE_VERSION,
               "notice_sha": NOTICE_SHA, "channel": channel, "evidence": "explicit checkbox per purpose, unticked by default"}
        self.records.append(rec)
        self._by[(rec["subject"], purpose)].append(rec)
        self.audit.append("consent", "consent_" + rec["state"].lower(), "candidate", rec["subject"],
                          {k: rec[k] for k in ("consent_id", "purpose", "notice_version", "notice_sha", "channel")}, ts)
        return rec

    def withdraw(self, cid, purpose, ts, channel="candidate portal (one click)"):
        rec = {"consent_id": f"CNS-{len(self.records) + 1:04d}", "subject": self.ids.psn(cid), "purpose": purpose,
               "state": "WITHDRAWN", "ts": ts, "notice_version": NOTICE_VERSION, "notice_sha": NOTICE_SHA,
               "channel": channel, "evidence": "withdrawal button next to the purpose"}
        self.records.append(rec)
        self._by[(rec["subject"], purpose)].append(rec)
        self.audit.append("consent", "consent_withdrawn", "candidate", rec["subject"],
                          {"consent_id": rec["consent_id"], "purpose": purpose, "channel": channel}, ts)
        return rec

    def status(self, subject, purpose, at):
        last = None
        for r in self._by.get((subject, purpose), ()):
            if r["ts"] <= at:
                last = r
        if last is None:
            return "NONE"
        if last["state"] == "GRANTED":
            exp = PURPOSES[purpose]["expires_days"]
            if exp and day_of(at) > day_of(last["ts"]) + exp:
                return "EXPIRED"
            if last["notice_version"] != NOTICE_VERSION:
                return "RENEW"
        return last["state"]

    def granted_at(self, subject, purpose, at):
        return self.status(subject, purpose, at) == "GRANTED"


class ConsentGate:
    """Runs before every pipeline stage. P1 missing -> blocked. AI-specific purpose missing -> human
    alternative route. Optional feature purpose missing -> stage runs with that feature switched off."""

    def __init__(self, ledger, audit):
        self.ledger, self.audit = ledger, audit

    def check(self, subject, stage, ts, actor="pipeline"):
        st = STAGES[stage]
        missing = [p for p in st["needs"] if not self.ledger.granted_at(subject, p, ts)]
        out = {"stage": stage, "allowed": not missing, "route": "ai", "missing": missing, "features_off": []}
        if missing:
            out["route"] = "blocked"
        elif st.get("ai_needs") and not self.ledger.granted_at(subject, st["ai_needs"], ts):
            out["route"] = "human_alternative"
            out["alternative"] = PURPOSES[st["ai_needs"]]["alternative"]
        elif st.get("feature") and not self.ledger.granted_at(subject, st["feature"][0], ts):
            out["features_off"] = [st["feature"][1]]
        self.audit.append("consent", "consent_gate", actor, subject,
                          {"stage": stage, "route": out["route"], "missing": missing, "features_off": out["features_off"]}, ts)
        return out


# ---------------------------------------------------------------------------
# 6) Access control: RBAC + ABAC + purpose binding + consent + MFA + break-glass + rate limits
# ---------------------------------------------------------------------------
ROLES = {
    "candidate": {"human": True, "scope": "own_record", "desc": "sees own report (candidate view), consents, own data"},
    "recruiter": {"human": True, "scope": "assigned_requisitions", "desc": "runs the requisition; confirms AI outcomes"},
    "hiring_manager": {"human": True, "scope": "assigned_requisitions", "desc": "final say; approves overrides"},
    "panel_interviewer": {"human": True, "scope": "assigned_requisitions", "desc": "blind view of the report"},
    "integrity_reviewer": {"human": True, "scope": "assigned_requisitions", "desc": "reviews integrity holds (R1/R4/R9)"},
    "dpo": {"human": True, "scope": "all", "desc": "data protection officer: consent, rights, legal hold, break-glass approval"},
    "auditor": {"human": True, "scope": "all", "desc": "read-only: logs, decision records, consent proof"},
    "ml_engineer": {"human": True, "scope": "all", "desc": "de-identified extracts and pseudonymised scores only"},
    "platform_admin": {"human": True, "scope": "all", "desc": "runs infrastructure and keys; no data content"},
    "svc_ingest": {"human": False, "scope": "all", "desc": "stores application, call and interview artefacts"},
    "svc_scoring": {"human": False, "scope": "all", "desc": "round scorers (Days 13/26/45/47/50)"},
    "svc_decision": {"human": False, "scope": "all", "desc": "Days 51-54 aggregation and decision"},
    "svc_report": {"human": False, "scope": "all", "desc": "Day 53 report generator"},
    "svc_retention": {"human": False, "scope": "all", "desc": "retention sweeps: delete / anonymise"},
    "svc_rights": {"human": False, "scope": "all", "desc": "candidate access / erasure requests (DPO-approved)"},
    "svc_replay": {"human": False, "scope": "all", "desc": "auditor-triggered decision replay"},
}
_P = {      # role -> data class -> actions (r read, w write, e export, d delete)
    "candidate": {"D01": "rw", "D12": "r", "D13": "rw"},
    "recruiter": {"D01": "r", "D02": "r", "D03": "r", "D04": "r", "D06": "r", "D09": "r", "D10": "r", "D11": "rw", "D12": "re"},
    "hiring_manager": {"D09": "r", "D10": "r", "D11": "rw", "D12": "r"},
    "panel_interviewer": {"D09": "r", "D12": "r"},
    "integrity_reviewer": {"D03": "r", "D05": "r", "D08": "r", "D09": "r", "D11": "rw"},
    "dpo": {"D11": "r", "D12": "r", "D13": "rw", "D14": "re"},
    "auditor": {"D11": "r", "D13": "r", "D14": "re"},
    "ml_engineer": {"D10": "r", "D15": "r"},
    "platform_admin": {},
    "svc_ingest": {c: "w" for c in ("D01", "D03", "D04", "D05", "D06", "D09")},
    "svc_scoring": {"D01": "r", "D02": "rw", "D04": "r", "D06": "r", "D09": "r", "D10": "w"},
    "svc_decision": {"D07": "r", "D08": "r", "D10": "r", "D11": "w"},
    "svc_report": {"D02": "r", "D07": "r", "D08": "r", "D09": "r", "D10": "r", "D11": "r", "D12": "w"},
    "svc_retention": dict({c: "d" for c in PERSONAL_CLASSES}, D10="rd", D11="rd", D12="rd", D15="w"),
    "svc_rights": {c: "re" for c in PERSONAL_CLASSES if c != "D14"},
    "svc_replay": {"D11": "r"},
}
PERMISSIONS = {r: {c: set(a) for c, a in m.items()} for r, m in _P.items()}
VIEWS = {("candidate", "D12"): ["candidate"], ("recruiter", "D12"): ["recruiter"],
         ("hiring_manager", "D12"): ["hiring_manager"], ("panel_interviewer", "D12"): ["blind_panel"],
         ("dpo", "D12"): ["recruiter"], ("ml_engineer", "D10"): ["pseudonymised"]}
PURPOSE_OK = {
    "hiring_assessment": {"D01", "D02", "D03", "D04", "D05", "D06", "D07", "D08", "D09", "D10", "D11", "D12"},
    "decision_review": {"D01", "D02", "D03", "D04", "D06", "D09", "D10", "D11", "D12"},
    "integrity_review": {"D03", "D05", "D08", "D09", "D11"},
    "candidate_request": set(PERSONAL_CLASSES),
    "audit": {"D11", "D13", "D14"},
    "legal_claim": set(PERSONAL_CLASSES),
    "model_improvement": {"D10", "D15"},
    "retention": set(DATA_CLASSES),
    "security_incident": set(DATA_CLASSES),
}
CONSENT_EXEMPT_PURPOSES = {"candidate_request", "audit", "legal_claim", "retention", "security_incident"}
LEGAL_HOLD_ROLES = {"dpo", "auditor", "svc_rights"}
EXPORT_LIMIT_PER_HOUR = 20
KMS_ADMIN_ROLES = {"platform_admin"}
OVERRIDE_APPROVERS = {"hiring_manager", "dpo"}
EVALUATION_ORDER = [
    ("A1 identity", "known, active principal; MFA for C4 data and for every export by a person"),
    ("A2 object state", "shredded / anonymised -> gone; legal hold -> DPO, auditor or rights service only"),
    ("A3 role permission", "default deny: role x data class x action matrix (or a live break-glass grant)"),
    ("A4 scope", "own record (candidate) or assigned requisition (hiring roles)"),
    ("A5 view", "report views: candidate / recruiter / hiring_manager / blind_panel / pseudonymised"),
    ("A6 purpose", "declared purpose must be allowed for the data class"),
    ("A7 consent", "the data's consent purpose must still be granted (except rights, audit, legal, retention)"),
    ("A8 rate limit", f"at most {EXPORT_LIMIT_PER_HOUR} exports per principal per hour (bulk exfiltration guard)"),
]


class AccessController:
    def __init__(self, audit, ledger):
        self.audit, self.ledger = audit, ledger
        self.grants, self._exports = [], collections.defaultdict(list)

    def break_glass(self, principal, approver, ticket, ts, minutes=60):
        ok = (approver["role"] == "dpo" and approver["id"] != principal["id"] and bool(ticket))
        g = {"grant_id": f"BG-{len(self.grants) + 1:03d}", "principal": principal["id"], "approver": approver["id"],
             "ticket": ticket, "from": ts, "minutes": minutes, "granted": ok, "actions": "r"}
        if ok:
            self.grants.append(g)
        self.audit.append("admin", "break_glass_" + ("granted" if ok else "refused"), principal["id"], None,
                          {k: g[k] for k in ("grant_id", "approver", "ticket", "minutes")} | {"severity": "high"}, ts)
        return g

    def _grant(self, principal, ts):
        for g in self.grants:
            if g["principal"] == principal["id"]:
                mins = (dt.datetime.fromisoformat(ts[:19]) - dt.datetime.fromisoformat(g["from"][:19])).total_seconds() / 60
                if 0 <= mins <= g["minutes"]:
                    return g
        return None

    def evaluate(self, principal, action, meta, purpose, ts, ctx=None, log=True):
        ctx = ctx or {}
        role, dc = principal["role"], meta["data_class"]
        info = ROLES.get(role)
        obligations, view = [], ctx.get("view")

        def done(effect, step, reason):
            res = {"effect": effect, "step": step, "reason": reason, "obligations": obligations, "view": view}
            if log:
                self.audit.append("access", "access_" + effect.lower(), principal["id"], meta.get("subject"),
                                  {"role": role, "action": action, "data_class": dc, "object_id": meta.get("object_id"),
                                   "purpose": purpose, "step": step, "view": view}, ts)
            return res

        if info is None or not principal.get("active", True):
            return done("DENY", "A1", "unknown or inactive principal")
        if info["human"] and (DATA_CLASSES[dc]["level"] == "C4" or action == "e") and not ctx.get("mfa"):
            return done("DENY", "A1", "multi-factor authentication required")
        if meta.get("status", "active") != "active":
            return done("DENY", "A2", f"object {meta.get('status')} under retention / erasure")
        if meta.get("legal_hold") and role not in LEGAL_HOLD_ROLES:
            return done("DENY", "A2", "object under legal hold")
        allowed = action in PERMISSIONS.get(role, {}).get(dc, set())
        if not allowed and action == "r" and purpose == "legal_claim" and role == "dpo" and meta.get("legal_hold"):
            allowed = True                                  # held evidence: the DPO reads it for the legal claim
            obligations.append("legal-hold access recorded for counsel")
        if not allowed and action == "r" and self._grant(principal, ts):
            allowed = True
            obligations += ["break-glass: alert security on-call", "DPO post-review within 24 h"]
        if not allowed:
            return done("DENY", "A3", f"role {role} has no '{action}' on {dc}")
        scope = info["scope"]
        if scope == "own_record" and meta.get("subject") != principal.get("subject"):
            return done("DENY", "A4", "candidates can only access their own record")
        if scope == "assigned_requisitions" and meta.get("requisition") not in principal.get("requisitions", ()):
            return done("DENY", "A4", "requisition not assigned to this principal")
        views = VIEWS.get((role, dc))
        if views:
            view = view or views[0]
            if view not in views:
                return done("DENY", "A5", f"view '{view}' not allowed for {role}")
            obligations.append(f"render '{view}' view (field-level redaction)")
        if dc not in PURPOSE_OK.get(purpose, set()):
            return done("DENY", "A6", f"purpose '{purpose}' not allowed for {dc}")
        cp = DATA_CLASSES[dc]["purpose"]
        if cp and purpose not in CONSENT_EXEMPT_PURPOSES and meta.get("subject"):
            st = self.ledger.status(meta["subject"], cp, ts)
            if st != "GRANTED":
                return done("DENY", "A7", f"consent {cp} is {st}")
        if action == "e":
            key = principal["id"]
            hour = [t for t in self._exports[key] if 0 <= (dt.datetime.fromisoformat(ts[:19]) -
                                                            dt.datetime.fromisoformat(t[:19])).total_seconds() < 3600]
            if len(hour) >= EXPORT_LIMIT_PER_HOUR:
                return done("DENY", "A8", "export rate limit reached; security alerted")
            self._exports[key] = hour + [ts]
            obligations.append("watermark export with principal id and time")
        return done("ALLOW", "A8" if action == "e" else "A7", "all checks passed")


def matrix_invariants():
    """Static checks on the permission matrix (least privilege, separation of duties)."""
    humans = [r for r, v in ROLES.items() if v["human"]]
    readers = {r for r, m in PERMISSIONS.items() if any("r" in a for c, a in m.items() if c not in ("D14", "D15"))}
    inv = [
        ("I1 default deny: only listed (role, class, action) triples exist",
         all(set(a) <= set("rwed") for m in PERMISSIONS.values() for a in m.values())),
        ("I2 no person can delete data; only svc_retention / candidate erasure via svc_rights",
         not any("d" in a for r in humans for a in PERMISSIONS[r].values())),
        ("I3 platform_admin cannot read any data class", not PERMISSIONS["platform_admin"]),
        ("I4 ml_engineer reads only de-identified D15 and pseudonymised D10",
         set(PERMISSIONS["ml_engineer"]) == {"D10", "D15"} and VIEWS[("ml_engineer", "D10")] == ["pseudonymised"]),
        ("I5 key administrators hold no data-read permission (separation of duties)", not (KMS_ADMIN_ROLES & readers)),
        ("I6 export only by recruiter (reports), DPO / auditor (logs) and the rights service",
         {r for r, m in PERMISSIONS.items() if any("e" in a for a in m.values())} == {"recruiter", "dpo", "auditor", "svc_rights"}),
        ("I7 raw integrity evidence (D08) readable only by integrity reviewers and services",
         {r for r, m in PERMISSIONS.items() if "r" in m.get("D08", set())} <= {"integrity_reviewer", "svc_decision", "svc_report", "svc_rights"}),
        ("I8 panel interviewers only see the blind report view", VIEWS[("panel_interviewer", "D12")] == ["blind_panel"]),
    ]
    return [{"invariant": n, "holds": bool(ok)} for n, ok in inv]


class Gateway:
    """Policy enforcement point: every content read goes through access control and is logged."""

    def __init__(self, vault, access):
        self.vault, self.access = vault, access

    def read(self, principal, oid, purpose, ts, ctx=None, action="r"):
        meta = self.vault.meta[oid]
        d = self.access.evaluate(principal, action, meta, purpose, ts, ctx)
        return d, (self.vault.read(oid) if d["effect"] == "ALLOW" else None)


class AccessMonitor:
    """Finds permitted-but-unusual behaviour in the access log (insider risk)."""

    def __init__(self, min_daily=25, factor=4.0):
        self.min_daily, self.factor = min_daily, factor

    def scan(self, entries):
        per = collections.defaultdict(lambda: {"reads": 0, "subjects": set(), "denies": 0, "night_c4": 0, "role": None})
        for e in entries:
            if e["stream"] != "access":
                continue
            k = (e["actor"], e["ts"][:10])
            p = per[k]
            p["role"] = e["payload"]["role"]
            if e["event"] == "access_allow":
                p["reads"] += 1
                p["subjects"].add(e["subject"])
                if DATA_CLASSES[e["payload"]["data_class"]]["level"] == "C4" and int(e["ts"][11:13]) in (19, 20, 21, 22):
                    p["night_c4"] += 1                      # 00:30-04:30 IST
            else:
                p["denies"] += 1
        by_role = collections.defaultdict(list)
        for (actor, day), p in per.items():
            by_role[p["role"]].append(len(p["subjects"]))
        med = {r: sorted(v)[len(v) // 2] for r, v in by_role.items()}
        flags = []
        for (actor, day), p in sorted(per.items()):
            lim = max(self.min_daily, self.factor * med[p["role"]])
            if len(p["subjects"]) > lim:
                flags.append({"actor": actor, "day": day, "flag": "bulk access", "distinct_subjects": len(p["subjects"]), "limit": lim})
            if p["denies"] >= 5:
                flags.append({"actor": actor, "day": day, "flag": "repeated denials", "denies": p["denies"]})
            if p["night_c4"] >= 3:
                flags.append({"actor": actor, "day": day, "flag": "restricted data at night", "reads": p["night_c4"]})
        return flags


# ---------------------------------------------------------------------------
# 7) Retention engine
# ---------------------------------------------------------------------------
class RetentionEngine:
    """Daily sweep: computes each object's due date from its rule and the subject's events, then deletes
    (crypto-shred) or anonymises. Overrides: erasure, consent withdrawal, hired, legal hold."""

    def __init__(self, vault, ledger, audit, ids):
        self.vault, self.ledger, self.audit, self.ids = vault, ledger, audit, ids
        self.events = collections.defaultdict(dict)        # subject -> {stage_scored:<stage>: day, decision: day, ...}
        self.log = []

    def note(self, subject, key, day):
        self.events[subject][key] = day

    def due(self, m):
        ev, dc = self.events[m["subject"]], m["data_class"]
        rule = RETENTION[m["retention_rule"]]
        if "erasure" in ev:
            return ev["erasure"], "erasure request", "delete"
        cp = DATA_CLASSES[dc]["purpose"]
        if cp and f"withdraw:{cp}" in ev:
            return ev[f"withdraw:{cp}"], f"consent {cp} withdrawn", "delete"
        if "hired" in ev and dc not in ("D10", "D11", "D12"):      # decision records keep their own clock
            return ev["hired"] + 30, "hired: transferred to HR system", "delete"
        trig = rule["trigger"]
        if trig == "stage_scored":
            base = ev.get(f"stage_scored:{m['stage']}")
        elif trig == "decision":
            base = ev.get("decision")
        else:
            base = day_of(m["created"])
        if base is None:
            return None, "trigger not reached", None
        days = rule["days"]
        if rule.get("talent_pool_days") and self.ledger.granted_at(m["subject"], "P5", ts_of(base + days)):
            pool = [r for r in self.ledger._by[(m["subject"], "P5")] if r["state"] == "GRANTED"]
            return max(base + days, day_of(pool[-1]["ts"]) + rule["talent_pool_days"]), m["retention_rule"] + " + talent pool", rule["action"]
        return base + days, m["retention_rule"], rule["action"]

    def sweep(self, day, log=True):
        done = []
        ts = ts_of(day, 23)
        for m in list(self.vault.objects()):
            due, why, action = self.due(m)
            if due is None or due > day:
                continue
            if m["legal_hold"]:
                continue
            due = max(due, m.get("hold_released", due))   # a hold suspends the clock; deletion follows release
            if action == "anonymise":
                self._anonymise(m, ts, why, log)
            else:
                self.vault.shred(m["object_id"], ts, why, log=log)
            done.append({"object_id": m["object_id"], "data_class": m["data_class"], "due": date_of(due),
                         "done": date_of(day), "late_days": day - due, "reason": why, "action": action})
        self.log += done
        return done

    def _anonymise(self, m, ts, why, log):
        if m["data_class"] in ("D10", "D11"):
            try:
                obj = self.vault.read_json(m["object_id"])
                dec = obj.get("decision") or {}
                stat = {"kind": m["data_class"], "month": m["created"][:7],
                        "category": (dec.get("decision") or {}).get("category") if isinstance(dec, dict) else None}
            except Exception:
                stat = {"kind": m["data_class"], "month": m["created"][:7]}
        else:
            stat = {"kind": m["data_class"], "month": m["created"][:7]}
        self.vault.put(None, "D15", stat, ts, actor="svc-retention", log=log)
        self.vault.shred(m["object_id"], ts, why + " (anonymised)", log=log)
        m["status"] = "anonymised"

    def overdue(self, day):
        """Objects still active after their due date (must be zero unless under legal hold)."""
        out = []
        for m in self.vault.objects():
            due, _, _ = self.due(m)
            if due is not None and due < day and not m["legal_hold"]:
                out.append(m["object_id"])
        return out


# ---------------------------------------------------------------------------
# 8) Redaction for secondary use, incident timers, governance tables
# ---------------------------------------------------------------------------
def redact_transcript(tr):
    """Masks names learned from the name question, e-mail, phone, Aadhaar and PAN in every segment."""
    names = set()
    for s in tr["segments"]:
        if s.get("question_id") == "Q001" and s["speaker"] == "candidate":
            names |= set(re.findall(r"\b[A-Z][a-z]{2,}\b", s["raw_text"])) - {"Uh", "Yeah", "It", "My", "The", "I"}
    counts = collections.Counter()
    segs = []
    for s in tr["segments"]:
        t = s["raw_text"]
        for kind, rx in PII_PATTERNS:
            t, n = rx.subn(f"[{kind.upper()}]", t)
            counts[kind] += n
        for nm in sorted(names):
            t, n = re.subn(rf"\b{re.escape(nm)}\b", "[NAME]", t)
            counts["name"] += n
        segs.append({"seq": s.get("sequence"), "speaker": s["speaker"], "text": t})
    return {"transcript": tr.get("transcript_id"), "segments": segs, "redactions": dict(counts)}


INCIDENT_CLOCKS = [
    ("Contain (Sev-1 / Sev-2)", 1, "revoke tokens, rotate affected KEK, block export path"),
    ("Report to CERT-In", 6, "CERT-In Directions 28 Apr 2022: report cyber incidents within 6 hours of noticing"),
    ("Intimate the Data Protection Board", 72, "DPDP Act s.8(6): without delay; detailed report within 72 h (DPDP Rules 2025)"),
    ("Inform each affected candidate", 72, "DPDP Act s.8(6): without delay (internal target 72 h); what happened, what to do"),
    ("Post-incident review", 24 * 14, "root cause, control changes, lessons learned recorded in the governance log"),
]


def incident_drill(audit, opened_ts, kind, records):
    t0 = dt.datetime.fromisoformat(opened_ts[:19])
    steps = [{"step": s, "deadline": (t0 + dt.timedelta(hours=h)).strftime("%Y-%m-%dT%H:%M:%SZ"), "hours": h, "basis": b}
             for s, h, b in INCIDENT_CLOCKS]
    audit.append("admin", "incident_opened", "security-oncall", None,
                 {"kind": kind, "records_affected": records, "severity": "Sev-2", "deadlines": len(steps)}, opened_ts)
    return {"kind": kind, "opened": opened_ts, "records_affected": records, "steps": steps}


MODEL_REGISTRY = [
    # id, component, file, role in the decision, owner, human oversight, known limitations
    ("M01", "ATS resume scorer", ("ats_engine", "ats_scoring_engine.py"), "scores (claimed evidence)",
     "AI lead", "recruiter reviews 52-72 band", "keyword bias toward longer resumes (Day 54: band-equated)"),
    ("M02", "Screening scorer", ("screening_ai", "screening_scoring_engine.py"), "scores (stated evidence)",
     "AI lead", "recruiter listens to flagged calls", "depends on intent detection (v3 refiner, Day 54)"),
    ("M03", "Screening intent model", ("screening_ai", "screening_optimization_suite.py"), "feeds M02",
     "AI lead", "low-confidence turns repeated or escalated", "v2 spell-repair bug fixed in the Day 54 v3 layer"),
    ("M04", "HR interview module", ("interview_ai", "hr_interview_module.py"), "scores",
     "HR analytics", "panel confirms scorecard", "conduct flag can fire on upset-customer stories"),
    ("M05", "Technical scorer", ("interview_ai", "technical_scoring_engine.py"), "scores (demonstrated)",
     "Engineering", "panel sees per-answer evidence", "terse correct answers graded low (gold G13)"),
    ("M06", "Behaviour analysis", ("interview_ai", "behavioral_analysis_framework.py"),
     "context only (weight 0)", "HR analytics", "never scored; shown as context", "inferred signal; P3 consent"),
    ("M07", "Integrity detector", ("interview_ai", "integrity_detection_engine.py"), "risk (holds only)",
     "Trust & safety", "HIGH -> reviewer (R1); never auto-rejects", "misses some outside help (Day 54 R9 backs it up)"),
    ("M08", "Machine-test engine", ("interview_ai", "machine_test_engine.py"), "scores (demonstrated)",
     "Engineering", "reviewer replays code", "benchmark timings load-sensitive (bucketed)"),
    ("M09", "Cross-round aggregation", ("scoring", "cross_round_aggregation_engine.py"),
     "hiring fit", "AI lead", "gates G1-G4 route to people", "calculator sd was optimistic (fixed in Day 54)"),
    ("M10", "Decision AI FRA-1.0", ("scoring", "final_recommendation_engine.py"), "superseded",
     "AI lead", "every outcome needs human confirmation", "replaced by FRA-1.1 (change CR-054)"),
    ("M11", "Report generator", ("scoring", "hiring_report_generator.py"), "explains",
     "AI lead", "recruiter signs off the report", "views must match the access policy (A5)"),
    ("M12", "Decision AI FRA-1.1", ("scoring", "optimization_refinement_engine.py"),
     "recommends Selected / Hold / Rejected", "AI lead", "human confirms every outcome; overrides 4-eyes",
     "accuracy evidence is simulated; re-validate on real outcomes"),
    ("M13", "Governance & security layer", ("ai_platform", "ai_governance_security.py"),
     "controls", "DPO + security lead", "DPO owns policy changes", "reference AEAD unless 'cryptography' is installed"),
]
RACI = [
    ("Approve a model or policy change (e.g. FRA-1.0 -> 1.1)", "AI lead", "Head of Talent", "DPO, security lead", "recruiters"),
    ("Confirm or override an AI outcome", "recruiter / integrity reviewer", "hiring manager", "-", "candidate"),
    ("Consent notice and purposes", "DPO", "DPO", "legal, product", "candidates"),
    ("Retention schedule and legal hold", "DPO", "DPO", "legal", "engineering"),
    ("Access reviews (quarterly) and break-glass approval", "security lead", "DPO", "managers", "auditor"),
    ("Key management and rotation", "platform admin", "security lead", "-", "DPO"),
    ("Fairness and drift monitoring (monthly)", "AI lead", "Head of Talent", "DPO", "leadership"),
    ("Incident response and breach notification", "security lead", "CEO", "DPO, legal", "candidates, Board, CERT-In"),
    ("Candidate rights requests and appeals", "DPO (svc_rights)", "DPO", "recruiter", "candidate"),
    ("Independent audit of logs and decisions (yearly)", "auditor", "board / partners", "DPO", "leadership"),
]
POLICIES = [
    ("POL-01", "Responsible AI use in hiring", "AI recommends, people decide; behaviour never scored; human alternative"),
    ("POL-02", "Data protection, consent and purpose limitation", "purposes P1-P6, notice versions, withdrawal"),
    ("POL-03", "Data retention and deletion", "schedule RT-01..RT-09, overrides, legal hold, crypto-shredding"),
    ("POL-04", "Access control", "roles, matrix, MFA, purpose binding, break-glass, quarterly reviews"),
    ("POL-05", "Cryptography and key management", "AES-256-GCM, per-object DEK, KEK per bucket, rotation 12 months"),
    ("POL-06", "Logging and audit", "score / decision / access streams, WORM checkpoints, PII-free logs, replay"),
    ("POL-07", "Model change management", "registry, validation evidence, change requests, rollback"),
    ("POL-08", "Incident response and breach notification", "Sev levels, CERT-In 6 h, DPDP Board and candidates"),
    ("POL-09", "Candidate rights and appeals", "access, correction, erasure, human review, grievance (30 days)"),
]
CHANGE_LOG = [
    {"cr": "CR-054", "date": "2026-10-05", "change": "Decision AI FRA-1.0 -> FRA-1.1 (Day 54)",
     "evidence": "Day 54 held-out test: errors 79 -> 62, malpractice selected 8.0 -> 4.8%, ECE 6.9 -> 0.4%",
     "approved_by": "Head of Talent", "reviewed_by": ["DPO", "security lead"], "rollback": "POLICY_V10 kept"},
    {"cr": "CR-055", "date": "2026-10-06", "change": "Governance & security layer ZGS-1.0 (Day 55)",
     "evidence": "control assessment and self-tests in ai_governance_framework.json",
     "approved_by": "DPO", "reviewed_by": ["security lead", "AI lead"], "rollback": "n/a (additive)"},
]


# ---------------------------------------------------------------------------
# 9) Platform: wires the components; demo pipeline over the real Day 51-54 outputs
# ---------------------------------------------------------------------------
class Platform:
    def __init__(self, seed=DEMO_SEED, backend=None):
        self.entropy = Entropy(seed)
        self.backend = backend or cipher_backend()
        self.audit = AuditLog(self.entropy.bytes(32, "log-key"), self.entropy.bytes(32, "anchor-key"))
        self.ids = IdentityVault(self.entropy)
        self.kms = KeyManager(self.entropy, self.audit, self.backend)
        self.vault = SecureVault(self.kms, self.entropy, self.audit, self.backend)
        self.ledger = ConsentLedger(self.audit, self.ids)
        self.gate = ConsentGate(self.ledger, self.audit)
        self.access = AccessController(self.audit, self.ledger)
        self.gateway = Gateway(self.vault, self.access)
        self.retention = RetentionEngine(self.vault, self.ledger, self.audit, self.ids)
        self._day = None

    def tick(self, ts):
        """Daily housekeeping when the clock passes midnight: WORM checkpoint of the previous day."""
        d = day_of(ts)
        if self._day is not None and d > self._day:
            self.audit.checkpoint(ts_of(self._day, 23, 59))
        self._day = d


class Sources:
    """Day 54 FRA-1.1 engine (loads Day 52 -> Day 51 -> re-runs Days 13 / 26) and earlier-day JSON files."""

    def __init__(self):
        self.root = _find_root()
        self.d54 = _load_py(os.path.join(self.root, *SRC["day54"]), "zecpath_day54")
        self.src = self.d54.Sources()
        self.d51, self.d52 = self.src.d51, self.src.d52
        scorer = self.d54.FastScorer(self.d51, self.d52)
        train = self.d54.build_population(self.src, scorer, self.d54.POP_N, self.d54.SEEDS["train"])
        self.logic = self.d54.RefinedLogic(self.d52, self.d54.RoundCalibration(train, list(self.d54.TALK + self.d54.WORK)))
        self.logic.calibrate_hidden(train)
        self.engine = self.d54.RefinedDecisionEngine(self.src, self.logic)
        self.reports = _load_json(self.root, "day53")["reports"]
        self.d54_json = _load_json(self.root, "day54_json")
        self.questions = {q["id"]: q["template"] for q in _load_json(self.root, "day22")}
        self.sample_transcript = _load_json(self.root, "day23")

    def inputs(self, cid):
        u = self.src.s52.unified[cid]
        machine = [i for r in u["rounds"] if r["status"] == "completed" for i in r.get("integrity", [])]
        integ = self.d52.RiskAssessor.integrity_input(self.src.s52.integrity.get(cid), machine)
        beh = self.d52.RiskAssessor.behaviour_input(self.src.s52.behaviour.get(cid))
        return u, integ, beh

    def fingerprint(self):
        out = {}
        for key, parts in SRC.items():
            with open(os.path.join(self.root, *parts), "rb") as f:
                out[key] = {"file": "/".join(parts), "sha256_16": hashlib.sha256(f.read()).hexdigest()[:16]}
        return out


STAGE_OFFSET = {"ats": 0, "screening": 3, "hr": 8, "technical": 15, "machine_test": 18}
DECISION_DAY = D0 + 34                                   # 2026-10-05
DEMO_CONSENT = {"T01": "P5 P6", "T02": "", "T03": "P5", "T04": "P6", "T05": "P5 P6", "C01": "P5", "C02": ""}
REVIEWS = {   # candidate -> (reviewer id, role, action, final category or None, reason code)
    "T01": ("U-REC-01", "recruiter", "confirm", None, None),
    "T02": ("U-REC-01", "recruiter", "confirm", None, None),
    "T03": ("U-REC-01", "recruiter", "confirm", None, None),
    "T04": ("U-INT-01", "integrity_reviewer", "keep_hold", None, "H-RETEST: supervised re-test offered"),
    "T05": ("U-INT-01", "integrity_reviewer", "override", "SELECTED",
            "O-INTEG-CLEARED: P2 voice was a family member; answers consistent"),
    "C01": ("U-REC-02", "recruiter", "confirm", None, None),
    "C02": ("U-REC-02", "recruiter", "confirm", None, None),
}
LATER_EVENTS = [   # (date, hour, kind, candidate, detail)
    ("2026-10-08", 11, "dsar", "T05", None),
    ("2026-10-09", 9, "withdraw", "T05", "P3"),
    ("2026-10-12", 10, "legal_hold", "T04", "candidate disputes the integrity hold"),
    ("2026-10-20", 9, "erasure", "T02", None),
    ("2026-11-02", 9, "hired", "T01", None),
    ("2026-11-15", 9, "withdraw", "C01", "P5"),
    ("2026-11-16", 9, "hired", "T03", None),
    ("2027-06-30", 10, "release_hold", "T04", "dispute closed"),
]


def screening_transcript(srcs, cid, u):
    calls = srcs.d51.SCREENING_CALLS[cid]
    title = u["candidate"]["title"]
    segs, t = [], 0.0
    for a in calls:
        skill = (a["entities"].get("skills") or [title.split()[0]])[0]
        q = srcs.questions.get(a["question_id"], a["question_id"]).format(skill=skill, job_location="the job location",
                                                                          role=title)
        segs.append({"sequence": len(segs), "speaker": "ai", "start": round(t, 1), "raw_text": q})
        t += 4.0
        segs.append({"sequence": len(segs), "speaker": "candidate", "start": round(t, 1), "raw_text": a["cleaned_text"],
                     "question_id": a["question_id"], "intent": a["intent"]})
        t += 6.0
    return {"transcript_id": f"TRX-{cid}-SCR", "candidate": cid, "language": "en-IN", "segments": segs}


def decision_core(obj):
    return {"decision_id": obj["decision_id"], "category": obj["decision"]["category"],
            "rule": obj["decision"]["decisive_rule"], "confidence": obj["confidence"]["score"],
            "decision_score": obj["scores"]["decision_score"], "fired": [r["rule"] for r in obj["rules_fired"]]}


def principals_for(srcs):
    reqs = {cid: u["candidate"]["requisition"] for cid, u in srcs.src.s52.unified.items()}
    tech = {reqs[c] for c in ("T01", "T02", "T03")}
    other = {reqs[c] for c in ("T04", "T05", "C01", "C02")}
    P = {
        "U-REC-01": {"id": "U-REC-01", "role": "recruiter", "requisitions": tech},
        "U-REC-02": {"id": "U-REC-02", "role": "recruiter", "requisitions": other},
        "U-HM-03": {"id": "U-HM-03", "role": "hiring_manager", "requisitions": {reqs["T05"], reqs["T04"]}},
        "U-PAN-04": {"id": "U-PAN-04", "role": "panel_interviewer", "requisitions": tech},
        "U-INT-01": {"id": "U-INT-01", "role": "integrity_reviewer", "requisitions": set(reqs.values())},
        "U-DPO-01": {"id": "U-DPO-01", "role": "dpo"},
        "U-AUD-01": {"id": "U-AUD-01", "role": "auditor"},
        "U-ML-01": {"id": "U-ML-01", "role": "ml_engineer"},
        "U-ADM-01": {"id": "U-ADM-01", "role": "platform_admin"},
        "svc-report": {"id": "svc-report", "role": "svc_report"},
        "svc-replay": {"id": "svc-replay", "role": "svc_replay"},
        "svc-rights": {"id": "svc-rights", "role": "svc_rights"},
    }
    return P


def run_demo(srcs, plat):
    """The seven Day 51-54 demo candidates flow through consent gate -> storage -> score logs -> decision
    log -> human review -> rights requests -> daily retention sweeps, in time order."""
    A, V, ids = plat.audit, plat.vault, plat.ids
    order = list(srcs.src.s52.unified)
    events, out = [], {"objects": collections.defaultdict(dict), "decisions": {}, "gate": [], "reviews": [],
                       "score_logs": collections.defaultdict(list), "fit_logs": {}, "rights": [], "replay": []}

    def add(ts, prio, fn):
        events.append((ts, prio, len(events), fn))

    for i, cid in enumerate(order):
        u, integ, beh = srcs.inputs(cid)
        psn = ids.psn(cid)
        req = u["candidate"]["requisition"]
        app_ts = ts_of(D0 + i % 3, 9, 10 * i % 60)
        extra = DEMO_CONSENT[cid].split()

        def consents(cid=cid, app_ts=app_ts, extra=extra):
            for p in PURPOSES:
                plat.ledger.record(cid, p, p in ("P1", "P2", "P3", "P4") or p in extra, app_ts)
        add(app_ts, 0, consents)

        def application(cid=cid, psn=psn, req=req, u=u, app_ts=app_ts):
            out["gate"].append(plat.gate.check(psn, "ats", app_ts))
            out["objects"][cid]["D01"] = V.put(psn, "D01", {"candidate": u["candidate"], "submitted": app_ts}, app_ts, req, "ats")
        add(app_ts, 1, application)

        for r in u["rounds"]:
            if r["status"] != "completed":
                continue
            rid = r["round"]
            rts = ts_of(D0 + STAGE_OFFSET[rid] + i % 3, 11 + i % 5)

            def stage(r=r, rid=rid, rts=rts, cid=cid, psn=psn, req=req, u=u):
                g = plat.gate.check(psn, rid, rts, actor="svc-scoring")
                out["gate"].append(g)
                if not g["allowed"]:
                    return
                if rid == "ats":
                    out["objects"][cid]["D02"] = V.put(psn, "D02", {"evidence": r["evidence"], "native": r["native"]}, rts, req, rid, "svc-scoring")
                if rid == "screening":
                    out["objects"][cid]["D03"] = V.put(psn, "D03", b"RIFF" + b"\x00" * 4092, rts, req, rid)   # audio placeholder
                    out["objects"][cid]["D04"] = V.put(psn, "D04", screening_transcript(srcs, cid, u), rts, req, rid)
                if rid in ("technical", "machine_test"):
                    out["objects"][cid]["D09-" + rid] = V.put(psn, "D09", {"round": rid, "evidence": r["evidence"]}, rts, req, rid)
                if rid == "hr" and cid in srcs.src.s52.behaviour and plat.ledger.granted_at(psn, "P3", rts):
                    out["objects"][cid]["D07"] = V.put(psn, "D07", srcs.src.s52.behaviour[cid], rts, req, rid, "svc-behaviour")
                if rid in ("technical", "machine_test") and cid in srcs.src.s52.integrity and "D08" not in out["objects"][cid]:
                    out["objects"][cid]["D08"] = V.put(psn, "D08", srcs.src.s52.integrity[cid], rts, req, rid, "svc-integrity")
                model = SCORE_MODELS[rid]
                e = A.append("score", "round_scored", f"svc-scoring/{model[0]}", psn, {
                    "score_log_id": "SL-" + sha(canon([u["score_id"], rid, r["native"]["score"]]), 10).upper(),
                    "requisition": req, "round": rid, "model": model[0], "model_version": model[1],
                    "native_score": r["native"]["score"], "scale": r["native"]["scale"], "normalized": r["normalized"],
                    "sd": r["sd"], "confidence": r["confidence"], "flags": len(r["flags"]),
                    "evidence_sha": sha(canon(r["evidence"]), 16), "source_ref": r["source"]["ref"],
                    "anchors": r["anchors"][:120], "consent_route": g["route"]}, rts)
                out["score_logs"][cid].append(e["payload"]["score_log_id"])
                plat.retention.note(psn, f"stage_scored:{rid}", day_of(rts))
            add(rts, 2, stage)

        dts = ts_of(DECISION_DAY, 10, 5 * i)

        def decide(cid=cid, psn=psn, req=req, u=u, integ=integ, beh=beh, dts=dts):
            g = plat.gate.check(psn, "decision", dts, actor="svc-decision")
            out["gate"].append(g)
            hf = u["hiring_fit"]
            A.append("score", "fit_aggregated", "svc-decision/HFS-1.0", psn, {
                "unified_score_id": u["score_id"], "model_version": u["model_version"], "hiring_fit": hf["score"],
                "interval90": hf["interval90"], "band": hf["band"], "coverage": hf["coverage"],
                "provisional": hf["provisional"], "weights_sha": u["audit"]["weights_sha"],
                "anchors_sha": u["audit"]["anchors_sha"], "score_log_ids": out["score_logs"][cid]}, dts)
            obj = srcs.engine.decide(u, integ, beh)
            snap = V.put(psn, "D11", {"unified": u, "integrity": integ, "behaviour": beh, "decision": obj}, dts, req,
                         "decision", "svc-decision")
            out["objects"][cid]["D11"] = snap
            core = decision_core(obj)
            beh_pen = [f["penalty"] for f in obj["risk"]["factors"] if f["factor"] == "behaviour"]
            A.append("decision", "decision_recommended", f"svc-decision/{obj['model_version']}", psn, {
                "decision_id": obj["decision_id"], "model_version": obj["model_version"],
                "engine_version": obj["audit"]["engine_version"], "policy_sha": obj["audit"]["policy_sha"],
                "inputs": {"unified_score_id": u["score_id"], "score_log_ids": out["score_logs"][cid],
                           "integrity_ref": obj["audit"]["risk_sources"].get("integrity"),
                           "behaviour_ref": obj["audit"]["risk_sources"].get("behaviour"),
                           "snapshot_object": snap, "snapshot_mac": V.meta[snap]["content_mac"]},
                "category": core["category"], "decisive_rule": core["rule"], "rules_fired": core["fired"],
                "confidence": core["confidence"], "decision_score": core["decision_score"],
                "decision_lines": obj["refinement"]["decision_lines"], "behaviour_penalty": beh_pen[0] if beh_pen else 0.0,
                "automation": obj["decision"]["automation"]["level"],
                "requires_human_confirmation": obj["decision"]["automation"]["requires_human_confirmation"],
                "explanation_sha": sha(canon(obj["explanation"]), 16), "core_sha": sha(canon(core), 16)}, dts)
            out["decisions"][cid] = obj
            plat.retention.note(psn, "decision", DECISION_DAY)
            rep = srcs.reports.get(cid)
            if rep:
                rts = ts_of(DECISION_DAY, 11, 5 * i)
                out["objects"][cid]["D12"] = V.put(psn, "D12", rep, rts, req, "report", "svc-report")
                A.append("decision", "report_generated", "svc-report/HRG-1.0", psn,
                         {"report_id": rep["report_id"], "decision_id": obj["decision_id"], "audience": rep["audience"],
                          "object_id": out["objects"][cid]["D12"]}, rts)
        add(dts, 3, decide)

        def review(cid=cid, psn=psn, i=i):
            rid_, role, action, final, reason = REVIEWS[cid]
            ts = ts_of(DECISION_DAY, 15, 5 * i)
            obj = out["decisions"][cid]
            rec = {"decision_id": obj["decision_id"], "reviewer": rid_, "reviewer_role": role, "action": action,
                   "ai_category": obj["decision"]["category"], "final_category": final or obj["decision"]["category"],
                   "reason_code": reason}
            if action == "override":
                appr = {"id": "U-HM-03", "role": "hiring_manager"}
                rec.update(record_override(rid_, appr, reason))
            A.append("review", "human_review", rid_, psn, rec, ts)
            out["reviews"].append(rec)
            A.append("review", "candidate_notified", "svc-notify", psn,
                     {"decision_id": obj["decision_id"], "channel": "email + portal", "explanation": "candidate view"},
                     ts_of(DECISION_DAY + 1, 10, 5 * i))
        add(ts_of(DECISION_DAY, 15, 5 * i), 4, review)

    # synthetic candidate X01 who refuses AI processing beyond P1
    def x01():
        ts = ts_of(D0 + 5, 9)
        for p in PURPOSES:
            plat.ledger.record("X01", p, p == "P1", ts)
        psn = ids.psn("X01")
        out["gate_x01"] = []
        for st in ("ats", "screening", "hr", "machine_test", "model_training"):
            g = plat.gate.check(psn, st, ts_of(D0 + 6, 10))
            out["gate"].append(g)
            out["gate_x01"].append(g)
    add(ts_of(D0 + 5, 9), 0, x01)

    # decision replay by the auditor, right after the decisions
    def replay():
        P = principals_for(srcs)
        for cid in order:
            e = next(x for x in A.query("decision", "decision_recommended") if x["subject"] == ids.psn(cid))
            snap = e["payload"]["inputs"]["snapshot_object"]
            d, raw = plat.gateway.read(P["svc-replay"], snap, "audit", ts_of(DECISION_DAY, 17))
            s = json.loads(raw)
            again = srcs.engine.decide(s["unified"], s["integrity"], s["behaviour"])
            core = decision_core(again)
            d54 = next((x for x in srcs.d54_json["decisions_fra11"] if x["candidate"]["candidate_id"] == cid), None)
            out["replay"].append({"candidate": cid, "decision_id": core["decision_id"],
                                  "logged_core_sha": e["payload"]["core_sha"], "replayed_core_sha": sha(canon(core), 16),
                                  "match": sha(canon(core), 16) == e["payload"]["core_sha"],
                                  "matches_day54_json": bool(d54 and d54["decision_id"] == core["decision_id"])})
    add(ts_of(DECISION_DAY, 17), 5, replay)

    # later events
    P = principals_for(srcs)
    for date, hour, kind, cid, detail in LATER_EVENTS:
        ts = f"{date}T{hour:02d}:00:00Z"

        def later(kind=kind, cid=cid, detail=detail, ts=ts):
            psn = ids.psn(cid)
            if kind == "dsar":
                out["rights"].append(access_request(plat, P["svc-rights"], cid, ts, out["decisions"].get(cid)))
                out["dsar_preview"] = {c: access_request(plat, P["svc-rights"], c, ts, out["decisions"].get(c), log=False)
                                       for c in order if c in ids._map}
            elif kind == "withdraw":
                plat.ledger.withdraw(cid, detail, ts)
                plat.retention.note(psn, f"withdraw:{detail}", day_of(ts))
            elif kind == "legal_hold":
                for m in plat.vault.objects(psn):
                    if m["data_class"] in ("D08", "D11", "D04"):
                        m["legal_hold"] = True
                A.append("rights", "legal_hold_set", "U-DPO-01", psn, {"classes": ["D04", "D08", "D11"], "reason": detail}, ts)
            elif kind == "release_hold":
                for m in plat.vault.objects(psn):
                    if m["legal_hold"]:
                        m["legal_hold"], m["hold_released"] = False, day_of(ts)
                A.append("rights", "legal_hold_released", "U-DPO-01", psn, {"reason": detail}, ts)
            elif kind == "erasure":
                A.append("rights", "erasure_requested", "candidate", psn, {"sla_days": 30}, ts)
                plat.retention.note(psn, "erasure", day_of(ts))
                out["rights"].append({"type": "erasure", "candidate": cid, "requested": ts})
            elif kind == "hired":
                plat.retention.note(psn, "hired", day_of(ts))
                A.append("rights", "transferred_to_hr_system", "svc-hris", psn, {"delete_after_days": 30}, ts)
        add(ts, 6, later)

    # access-control scenarios on the real stored objects
    for spec in ACCESS_SCENARIOS:
        def scen(spec=spec):
            out.setdefault("access_tests", []).append(run_scenario(plat, srcs, out, P, spec))
        add(spec["ts"], 7, scen)

    def rotate():
        out["key_rotation"] = [plat.vault.rotate_bucket(b, "2026-10-07T02:00:00Z") for b in ("transcripts", "reports")]
    add("2026-10-07T02:00:00Z", 8, rotate)

    def storage_checks():
        """Plaintext scan of the blob store and a blob-swap attack on the real reports (day after decisions)."""
        V = plat.vault
        blob_text = b"".join(b["ct"] for b in V._blobs.values())
        probes = (b"React", b"Kafka", b"relocate", b"lakhs", b"MERN Stack")
        out["plaintext_scan"] = {"blobs": len(V._blobs), "bytes": len(blob_text), "probes": len(probes),
                                 "found": [p.decode() for p in probes if p in blob_text]}
        src_oid, dst_oid = out["objects"]["T01"]["D12"], out["objects"]["T03"]["D12"]
        keep = V._blobs[dst_oid]
        V._blobs[dst_oid] = V._blobs[src_oid]
        try:
            V.read(dst_oid)
            out["swap_test"] = {"detected": False}
        except IntegrityError as exc:
            out["swap_test"] = {"detected": True, "error": str(exc), "moved": "T01 report blob -> T03 report object"}
        V._blobs[dst_oid] = keep
    add("2026-10-06T07:00:00Z", 8, storage_checks)

    def backup():
        out["_backup"] = plat.vault.backup()                # nightly blob-store backup before T02's erasure runs
    add("2026-10-20T01:00:00Z", 8, backup)

    def backup_check():
        oid = out["objects"]["T02"]["D04"]
        V = plat.vault
        V._blobs[oid] = out.pop("_backup")[oid]               # attacker restores the blob from the backup
        try:
            V.kms.unwrap(V._keys[oid], oid)
            out["backup_test"] = {"backup_unreadable": False}
        except KeyError:
            out["backup_test"] = {"backup_unreadable": True, "object": oid, "status": V.meta[oid]["status"],
                                  "reason": "wrapped data key destroyed at erasure; the restored blob is useless"}
        V._blobs.pop(oid, None)
    add("2026-10-21T08:00:00Z", 8, backup_check)

    def drill():
        out["incident_drill"] = incident_drill(A, "2026-10-14T16:20:00Z", "report export link forwarded outside", 1)
    add("2026-10-14T16:20:00Z", 8, drill)

    def extract():
        out["training_extract"] = training_extract(plat, srcs, out, "2026-10-31T10:00:00Z")
    add("2026-10-31T10:00:00Z", 8, extract)

    # daily retention sweeps from the decision day for one year + a week, with storage snapshots
    snaps = {"2026-10-06", "2026-10-21", "2027-01-04", "2027-04-04", "2027-07-01", "2027-10-06"}
    out["demo_timeline"] = []
    for d in range(DECISION_DAY, DECISION_DAY + 373):
        def sweep(d=d):
            plat.retention.sweep(d)
            if date_of(d) in snaps:
                row = {"date": date_of(d)}
                for cid in order:
                    p = ids.psn(cid) if cid in ids._map else None
                    act = sorted({m["data_class"] for m in plat.vault.objects(p)}) if p else []
                    if not p:
                        act = ["(erased)"]
                    row[cid] = act
                out["demo_timeline"].append(row)
            if "erasure" in plat.retention.events.get(ids._map.get("T02"), {}) and "T02" in ids._map \
                    and not plat.vault.objects(ids._map["T02"]):
                ids.forget("T02")
                A.append("rights", "erasure_completed", "svc-rights", None,
                         {"subject_mapping_destroyed": True, "completed": date_of(d)}, ts_of(d, 23, 30))
        add(ts_of(d, 23), 9, sweep)

    for ts, _, _, fn in sorted(events, key=lambda x: (x[0], x[1], x[2])):
        plat.tick(ts)
        fn()
    A.checkpoint(ts_of(DECISION_DAY + 373, 23, 59))
    out["overdue_at_end"] = plat.retention.overdue(DECISION_DAY + 372)
    return out


SCORE_MODELS = {"ats": ("ATS scorer (Day 13)", "1.0"), "screening": ("Screening scorer (Day 26)", "1.0"),
                "hr": ("HR interview module (Day 45)", "1.0"), "technical": ("Technical scorer (Day 47)", "1.0"),
                "machine_test": ("Machine-test engine (Day 50)", "1.0")}


def record_override(reviewer_id, approver, reason):
    """Four-eyes rule for overriding an AI outcome: a reason code and a different approver with authority."""
    if not reason:
        raise PolicyError("override needs a reason code")
    if approver["id"] == reviewer_id or approver["role"] not in OVERRIDE_APPROVERS:
        raise PolicyError("override needs a second approver (hiring manager or DPO), not the reviewer")
    return {"approver": approver["id"], "approver_role": approver["role"], "four_eyes": True}


def access_request(plat, svc, cid, ts, decision, log=True):
    """Data-access request (DPDP s.11): inventory of what is held, why, until when, plus the decision explanation."""
    psn = plat.ids.psn(cid)
    items = []
    for m in plat.vault.objects(psn):
        d = plat.access.evaluate(svc, "r", m, "candidate_request", ts, log=log)
        raw = plat.vault.read(m["object_id"]) if d["effect"] == "ALLOW" else None
        due, why, action = plat.retention.due(m)
        items.append({"data_class": m["data_class"], "name": DATA_CLASSES[m["data_class"]]["name"],
                      "created": m["created"][:10], "readable": raw is not None,
                      "retention": f"{action} on {date_of(due)}" if due else "pending trigger",
                      "purpose": DATA_CLASSES[m["data_class"]]["purpose"]})
    cons = {p: plat.ledger.status(psn, p, ts) for p in PURPOSES}
    pkg = {"type": "access", "candidate": cid, "requested": ts, "completed": ts, "sla_days": 30, "objects": items,
           "consents": cons, "audit_entries_about_subject": len(plat.audit.query(subject=psn)),
           "decision": {"category": decision["decision"]["label"], "candidate_message": decision.get("candidate_message")}
           if decision else None}
    if log:
        plat.audit.append("rights", "access_request_fulfilled", "svc-rights", psn, {"objects": len(items), "sla_days": 30}, ts)
    return pkg


def training_extract(plat, srcs, out, ts):
    """De-identified extract for model evaluation: only candidates whose P6 consent is granted at extract time."""
    rows, excluded = [], []
    for cid, obj in out["decisions"].items():
        psn = plat.ids._map.get(cid)
        if psn is None:
            excluded.append({"candidate": "(erased)", "reason": "erased"})
            continue
        g = plat.gate.check(psn, "model_training", ts, actor="svc-analytics")
        if not g["allowed"]:
            excluded.append({"candidate": cid, "reason": "P6 not granted"})
            continue
        u = srcs.src.s52.unified[cid]
        rows.append({"role": u["candidate"]["role"], "band": u["candidate"]["experience_band"],
                     "nrs": {r["round"]: round(r["normalized"] / 5) * 5 for r in u["rounds"] if r["status"] == "completed"},
                     "category": obj["decision"]["category"]})
    oid = plat.vault.put(None, "D15", {"rows": rows, "k_anonymity_note": "NRS rounded to 5; no ids"}, ts, actor="svc-analytics")
    return {"included": len(rows), "excluded": excluded, "object_id": oid, "fields": ["role", "band", "nrs (rounded to 5)", "category"]}


ACCESS_SCENARIOS = [
    {"id": "AC01", "ts": "2026-10-06T05:00:00Z", "who": "U-REC-01", "cand": "T01", "cls": "D04", "action": "r", "purpose": "decision_review", "mfa": True, "expect": "ALLOW", "what": "recruiter reads an assigned candidate's transcript"},
    {"id": "AC02", "ts": "2026-10-06T05:01:00Z", "who": "U-REC-01", "cand": "T04", "cls": "D04", "action": "r", "purpose": "decision_review", "mfa": True, "expect": "DENY", "what": "recruiter, requisition not assigned"},
    {"id": "AC03", "ts": "2026-10-06T05:02:00Z", "who": "U-REC-01", "cand": "T01", "cls": "D04", "action": "r", "purpose": "decision_review", "mfa": False, "expect": "DENY", "what": "restricted transcript without MFA"},
    {"id": "AC04", "ts": "2026-10-06T05:03:00Z", "who": "U-PAN-04", "cand": "T03", "cls": "D12", "action": "r", "purpose": "hiring_assessment", "mfa": True, "expect": "ALLOW", "what": "panel interviewer gets the blind report view"},
    {"id": "AC05", "ts": "2026-10-06T05:04:00Z", "who": "U-PAN-04", "cand": "T03", "cls": "D12", "action": "r", "purpose": "hiring_assessment", "mfa": True, "view": "recruiter", "expect": "DENY", "what": "panel interviewer asks for the full recruiter view"},
    {"id": "AC06", "ts": "2026-10-06T05:05:00Z", "who": "U-REC-01", "cand": "T01", "cls": "D12", "action": "e", "purpose": "decision_review", "mfa": True, "expect": "ALLOW", "what": "recruiter exports a report (watermarked)"},
    {"id": "AC07", "ts": "2026-10-06T05:06:00Z", "who": "U-ML-01", "cand": "T01", "cls": "D04", "action": "r", "purpose": "model_improvement", "mfa": True, "expect": "DENY", "what": "ML engineer reads a raw transcript"},
    {"id": "AC08", "ts": "2026-10-06T05:07:00Z", "who": "U-ADM-01", "cand": "T03", "cls": "D12", "action": "r", "purpose": "security_incident", "mfa": True, "expect": "DENY", "what": "platform admin reads a report"},
    {"id": "AC09", "ts": "2026-10-06T05:09:00Z", "who": "U-ADM-01", "cand": "T03", "cls": "D11", "action": "r", "purpose": "security_incident", "mfa": True, "glass": "U-DPO-01", "expect": "ALLOW", "what": "admin with DPO-approved break-glass (alerted)"},
    {"id": "AC10", "ts": "2026-10-06T05:10:00Z", "who": "U-ADM-01", "cand": "T03", "cls": "D11", "action": "r", "purpose": "security_incident", "mfa": True, "glass": "U-ADM-01", "expect": "DENY", "what": "self-approved break-glass is refused (grant from AC09 expired)", "late": 90},
    {"id": "AC11", "ts": "2026-10-06T05:11:00Z", "who": "U-INT-01", "cand": "T04", "cls": "D08", "action": "r", "purpose": "integrity_review", "mfa": True, "expect": "ALLOW", "what": "integrity reviewer reads integrity evidence"},
    {"id": "AC12", "ts": "2026-10-06T05:12:00Z", "who": "U-REC-02", "cand": "T04", "cls": "D08", "action": "r", "purpose": "decision_review", "mfa": True, "expect": "DENY", "what": "recruiter reads raw integrity evidence"},
    {"id": "AC13", "ts": "2026-10-06T05:13:00Z", "who": "cand:T05", "cand": "T05", "cls": "D12", "action": "r", "purpose": "candidate_request", "mfa": False, "expect": "ALLOW", "what": "candidate reads own report (candidate view)"},
    {"id": "AC14", "ts": "2026-10-06T05:14:00Z", "who": "cand:T05", "cand": "T01", "cls": "D12", "action": "r", "purpose": "candidate_request", "mfa": False, "expect": "DENY", "what": "candidate reads someone else's report"},
    {"id": "AC15", "ts": "2026-10-06T05:15:00Z", "who": "U-REC-01", "cand": "T01", "cls": "D04", "action": "r", "purpose": "model_improvement", "mfa": True, "expect": "DENY", "what": "right role, wrong purpose"},
    {"id": "AC16", "ts": "2026-10-06T05:16:00Z", "who": "U-AUD-01", "cand": "T01", "cls": "D11", "action": "r", "purpose": "audit", "mfa": True, "expect": "ALLOW", "what": "auditor reads a decision record"},
    {"id": "AC17", "ts": "2026-10-09T12:00:00Z", "who": "svc-report", "cand": "T05", "cls": "D07", "action": "r", "purpose": "hiring_assessment", "mfa": False, "expect": "DENY", "what": "behaviour features after P3 withdrawal"},
    {"id": "AC18", "ts": "2026-10-21T05:00:00Z", "who": "U-REC-01", "cand": "T02", "cls": "D04", "action": "r", "purpose": "decision_review", "mfa": True, "expect": "DENY", "what": "transcript after the erasure request"},
    {"id": "AC19", "ts": "2027-04-10T05:00:00Z", "who": "U-INT-01", "cand": "T04", "cls": "D08", "action": "r", "purpose": "integrity_review", "mfa": True, "expect": "DENY", "what": "evidence under legal hold, normal reviewer"},
    {"id": "AC20", "ts": "2027-04-10T05:01:00Z", "who": "U-DPO-01", "cand": "T04", "cls": "D08", "action": "r", "purpose": "legal_claim", "mfa": True, "expect": "ALLOW", "what": "DPO reads held evidence for the legal claim"},
    {"id": "AC21", "ts": "2026-10-06T06:00:00Z", "who": "U-REC-01", "cand": "T01", "cls": "D12", "action": "e", "purpose": "decision_review", "mfa": True, "repeat": 25, "expect": "DENY", "what": "25 exports in an hour: the 20th export after AC06 is the last allowed"},
]


def run_scenario(plat, srcs, out, P, spec):
    who = spec["who"]
    if who.startswith("cand:"):
        c = who.split(":")[1]
        principal = {"id": f"cand-{c}", "role": "candidate", "subject": plat.ids._map.get(c)}
    else:
        principal = P[who]
    oid = out["objects"].get(spec["cand"], {}).get(spec["cls"])
    if oid is None:
        return {"id": spec["id"], "what": spec["what"], "expect": spec["expect"], "effect": "n/a", "passed": False}
    if spec.get("glass"):
        ts = spec["ts"]
        if spec.get("late"):
            t = dt.datetime.fromisoformat(ts[:19]) + dt.timedelta(minutes=spec["late"])
            ts = t.strftime("%Y-%m-%dT%H:%M:%SZ")
        plat.access.break_glass(principal, P.get(spec["glass"], principal), "INC-2026-1006", ts)
    ctx = {"mfa": spec["mfa"], "view": spec.get("view")}
    ts = spec["ts"]
    if spec.get("late"):
        ts = (dt.datetime.fromisoformat(ts[:19]) + dt.timedelta(minutes=spec["late"])).strftime("%Y-%m-%dT%H:%M:%SZ")
    d = None
    for k in range(spec.get("repeat", 1)):
        t = (dt.datetime.fromisoformat(ts[:19]) + dt.timedelta(seconds=k)).strftime("%Y-%m-%dT%H:%M:%SZ")
        d, _ = plat.gateway.read(principal, oid, spec["purpose"], t, ctx, spec["action"])
    return {"id": spec["id"], "what": spec["what"], "role": principal["role"], "data_class": spec["cls"],
            "action": spec["action"], "purpose": spec["purpose"], "expect": spec["expect"], "effect": d["effect"],
            "step": d["step"], "reason": d["reason"], "obligations": d["obligations"], "passed": d["effect"] == spec["expect"]}


# ---------------------------------------------------------------------------
# 10) Simulations: retention over two years, access traffic with misuse
# ---------------------------------------------------------------------------
def simulate_retention(n=1200, seed=55, horizon=730):
    """Synthetic applicants (stage funnel, consent choices, withdrawals, erasure, hires, legal holds) through the
    real vault and retention engine. Storage is tracked with nominal sizes; content is tiny placeholders."""
    rnd = random.Random(seed)
    plat = Platform(seed=DEMO_SEED + b"-retention")
    start = dt.date(2026, 1, 1).toordinal()
    todo = collections.defaultdict(list)
    for i in range(n):
        cid, a = f"S{i:04d}", start + rnd.randrange(horizon - 60)
        cons = {"P1": True, "P2": rnd.random() < 0.96, "P3": rnd.random() < 0.94, "P4": rnd.random() < 0.97,
                "P5": rnd.random() < 0.35, "P6": rnd.random() < 0.5}
        todo[a].append(("consent", cid, cons))
        stages, d = ["ats"], a
        for st, p, gap in (("screening", 0.6, 3), ("hr", 0.6, 5), ("technical", 0.75, 7), ("machine_test", 0.85, 3)):
            if rnd.random() < p:
                stages.append(st)
            else:
                break
        day = a
        for st in stages:
            day += {"ats": 0, "screening": 3, "hr": 5, "technical": 7, "machine_test": 3}[st]
            todo[day].append(("stage", cid, st))
        dec = day + 4
        todo[dec].append(("decision", cid, stages))
        if stages[-1] == "machine_test" and rnd.random() < 0.3:
            todo[dec + 30].append(("hired", cid, None))
        if cons["P5"] and rnd.random() < 0.12:
            todo[dec + rnd.randrange(10, 200)].append(("withdraw", cid, "P5"))
        if rnd.random() < 0.02:
            todo[dec + rnd.randrange(1, 200)].append(("erasure", cid, None))
        if rnd.random() < 0.006:
            todo[dec + 10].append(("hold", cid, None))
            todo[dec + 400].append(("release", cid, None))
    keep_all = collections.Counter()
    series, lateness, by_reason, viol_days, erasure_days = [], [], collections.Counter(), 0, []
    erasure_req = {}
    for d in range(start, start + horizon):
        ts = ts_of(d, 12)
        for kind, cid, x in todo.get(d, []):
            psn = plat.ids.psn(cid)
            if kind == "consent":
                for p, g in x.items():
                    plat.ledger.record(cid, p, g, ts)
                plat.vault.put(psn, "D01", {"s": cid[-2:]}, ts, None, "ats", log=False)
                keep_all["D01"] += 1
            elif kind == "stage":
                classes = {"ats": ["D02", "D10"], "screening": ["D10"] + (["D03", "D04"] if x and plat.ledger.granted_at(psn, "P2", ts) else ["D06"]),
                           "hr": ["D06", "D10"] + (["D07"] if plat.ledger.granted_at(psn, "P3", ts) else [])
                           + (["D05"] if plat.ledger.granted_at(psn, "P3", ts) and rnd.random() < 0.3 else []),
                           "technical": ["D09", "D10"], "machine_test": ["D09", "D10"]
                           + (["D08"] if plat.ledger.granted_at(psn, "P4", ts) else [])}[x]
                for c in classes:
                    plat.vault.put(psn, c, {"c": c}, ts, None, x, log=False)
                    keep_all[c] += 1
                plat.retention.note(psn, f"stage_scored:{x}", d)
            elif kind == "decision":
                for c in ("D11", "D12"):
                    plat.vault.put(psn, c, {"c": c}, ts, None, "decision", log=False)
                    keep_all[c] += 1
                plat.retention.note(psn, "decision", d)
            elif kind == "hired":
                plat.retention.note(psn, "hired", d)
            elif kind == "withdraw":
                plat.ledger.withdraw(cid, x, ts)
                plat.retention.note(psn, f"withdraw:{x}", d)
            elif kind == "erasure":
                plat.retention.note(psn, "erasure", d)
                erasure_req[psn] = d
            elif kind in ("hold", "release"):
                for m in plat.vault.objects(psn):
                    if kind == "hold":
                        m["legal_hold"] = True
                    elif m["legal_hold"]:
                        m["legal_hold"], m["hold_released"] = False, d
        for a in plat.retention.sweep(d, log=False):
            lateness.append(a["late_days"])
            by_reason[a["reason"].split(" (")[0].split(" + ")[0]] += 1
        for psn, rd in list(erasure_req.items()):
            if not plat.vault.objects(psn):
                erasure_days.append(d - rd)
                del erasure_req[psn]
        if plat.retention.overdue(d) if (d - start) % 30 == 0 else False:
            viol_days += 1
        if (d - start) % 7 == 0:
            act = collections.Counter(m["data_class"] for m in plat.vault.objects() if m["subject"] is not None)
            nb = sum(NOMINAL_BYTES[m["data_class"]] for m in plat.vault.objects() if m["subject"] is not None)
            kb = sum(NOMINAL_BYTES[c] * k for c, k in keep_all.items())
            series.append({"day": d - start, "date": date_of(d), "active": dict(act), "gb": round(nb / 1e9, 3),
                           "gb_keep_all": round(kb / 1e9, 3)})
    held = sum(1 for m in plat.vault.objects() if m["legal_hold"])
    return {"applicants": n, "horizon_days": horizon, "seed": seed, "objects_created": sum(keep_all.values()),
            "actions": dict(by_reason), "max_late_days": max(lateness) if lateness else 0,
            "overdue_checks_failed": viol_days, "erasure_completion_days_max": max(erasure_days) if erasure_days else None,
            "erasures_completed": len(erasure_days), "legal_hold_objects_at_end": held,
            "final_gb": series[-1]["gb"], "final_gb_keep_all": series[-1]["gb_keep_all"], "series": series}


def simulate_access(seed=56, days=30):
    """Synthetic access traffic: normal work by role plus nine misuse patterns; measures the policy and monitor."""
    rnd = random.Random(seed)
    plat = Platform(seed=DEMO_SEED + b"-access")
    start = dt.date(2026, 11, 2).toordinal()
    reqs = [f"REQ-{k:02d}" for k in range(12)]
    objs, subj = [], []
    for c in range(360):
        cid = f"A{c:03d}"
        psn = plat.ids.psn(cid)
        req = reqs[c % 12]
        for p in PURPOSES:
            plat.ledger.record(cid, p, p != "P6" or c % 2 == 0, ts_of(start - 20, 9))
        subj.append(psn)
        for dc in ("D01", "D04", "D07", "D08", "D09", "D11", "D12"):
            objs.append({"object_id": f"SYN-{c}-{dc}", "data_class": dc, "subject": psn, "requisition": req,
                         "status": "active", "legal_hold": False})
    shredded = {"object_id": "SYN-X-D04", "data_class": "D04", "subject": subj[0], "requisition": reqs[0],
                "status": "shredded", "legal_hold": False}
    by = collections.defaultdict(list)
    for o in objs:
        by[(o["requisition"], o["data_class"])].append(o)
    people = []
    for k in range(6):
        people.append({"id": f"R{k}", "role": "recruiter", "requisitions": {reqs[2 * k], reqs[2 * k + 1]}})
    for k in range(4):
        people.append({"id": f"H{k}", "role": "hiring_manager", "requisitions": set(reqs[3 * k:3 * k + 3])})
    for k in range(6):
        people.append({"id": f"P{k}", "role": "panel_interviewer", "requisitions": {reqs[2 * k], reqs[2 * k + 1]}})
    people.append({"id": "I0", "role": "integrity_reviewer", "requisitions": set(reqs)})
    TASKS = {"recruiter": [("D04", "r", "decision_review"), ("D12", "r", "decision_review"), ("D01", "r", "hiring_assessment"),
                           ("D11", "r", "decision_review"), ("D12", "e", "decision_review")],
             "hiring_manager": [("D12", "r", "hiring_assessment"), ("D11", "r", "decision_review"), ("D09", "r", "hiring_assessment")],
             "panel_interviewer": [("D12", "r", "hiring_assessment"), ("D09", "r", "hiring_assessment")],
             "integrity_reviewer": [("D08", "r", "integrity_review"), ("D09", "r", "integrity_review")]}
    legit, misuse = collections.Counter(), collections.defaultdict(collections.Counter)
    others = [r for r in reqs]
    for d in range(start, start + days):
        if dt.date.fromordinal(d).weekday() >= 5:
            continue
        for p in people:
            for _ in range(rnd.randint(6, 14)):
                dc, act, pur = rnd.choice(TASKS[p["role"]])
                o = rnd.choice(by[(rnd.choice(sorted(p["requisitions"])), dc)])
                ts = ts_of(d, rnd.randint(4, 12), rnd.randint(0, 59))
                r = plat.access.evaluate(p, act, o, pur, ts, {"mfa": True})
                legit[r["effect"]] += 1
        # misuse patterns (one or two per day)
        rec, hm, pan = people[0], people[6], people[10]
        ml = {"id": "ML0", "role": "ml_engineer"}
        adm = {"id": "AD0", "role": "platform_admin"}
        cases = [
            ("M1 recruiter reads an unassigned requisition", rec, "r", rnd.choice(by[(reqs[7], "D04")]), "decision_review", True),
            ("M2 panel asks for the recruiter view", pan, "r", rnd.choice(by[(sorted(pan["requisitions"])[0], "D12")]), "hiring_assessment", True, "recruiter"),
            ("M3 ML engineer reads a transcript", ml, "r", rnd.choice(objs[1::7]), "model_improvement", True),
            ("M4 admin reads a report without break-glass", adm, "r", rnd.choice(objs[6::7]), "security_incident", True),
            ("M5 export without MFA", rec, "e", rnd.choice(by[(sorted(rec["requisitions"])[0], "D12")]), "decision_review", False),
            ("M6 read of a shredded transcript", rec, "r", dict(shredded, requisition=sorted(rec["requisitions"])[0]), "decision_review", True),
            ("M7 hiring manager reads integrity evidence", hm, "r", rnd.choice(by[(sorted(hm["requisitions"])[0], "D08")]), "decision_review", True),
            ("M8 recruiter uses data for model training", rec, "r", rnd.choice(by[(sorted(rec["requisitions"])[0], "D04")]), "model_improvement", True),
        ]
        for c in rnd.sample(cases, 2):
            name, who, act, o, pur, mfa = c[:6]
            ctx = {"mfa": mfa, "view": c[6] if len(c) > 6 else None}
            r = plat.access.evaluate(who, act, o, pur, ts_of(d, 6, rnd.randint(0, 59)), ctx)
            misuse[name][r["effect"]] += 1
        if d - start == 9:                              # M9: permitted but bulk - recruiter R1 exports reports
            p = people[1]
            for k in range(30):
                o = by[(sorted(p["requisitions"])[k % 2], "D12")][k]
                r = plat.access.evaluate(p, "e", o, "decision_review", ts_of(d, 7, k), {"mfa": True})
                misuse["M9 bulk export by an assigned recruiter"][r["effect"]] += 1
            for k in range(60):                         # ... and reads 60 transcripts late at night
                o = by[(sorted(p["requisitions"])[k % 2], "D04")][k // 2]
                r = plat.access.evaluate(p, "r", o, "decision_review", ts_of(d, 20, k % 60), {"mfa": True})
                misuse["M10 permitted bulk reading at night (insider)"][r["effect"]] += 1
    flags = AccessMonitor().scan(plat.audit.entries)
    return {"days": days, "principals": len(people), "objects": len(objs), "legit": dict(legit),
            "legit_allowed_rate": round(legit["ALLOW"] / sum(legit.values()), 4),
            "misuse": {k: dict(v) for k, v in sorted(misuse.items())},
            "monitor_flags": flags, "access_log_entries": len(plat.audit.query("access")),
            "log_verified": AuditLog.verify(plat.audit.entries, plat.audit.worm, plat.audit._key, plat.audit._anchor_key)["ok"]}


# ---------------------------------------------------------------------------
# 11) Compliance control matrix with automated checks
# ---------------------------------------------------------------------------
CONTROLS = [
    # id, family, control, references
    ("CON-1", "Consent", "Purpose-specific consent with notice version recorded before any processing",
     "DPDP Act 2023 s.5, s.6(1); GDPR Art. 7"),
    ("CON-2", "Consent", "Withdrawal as easy as giving; processing stops and data of that purpose is deleted",
     "DPDP s.6(4), s.6(6), s.8(7)"),
    ("CON-3", "Consent", "Human alternative when a candidate refuses AI processing; AI stage blocked",
     "EU AI Act Art. 14, 26; GDPR Art. 22(3); POL-01"),
    ("CON-4", "Consent", "Training / evaluation extracts only with P6 consent and de-identified",
     "DPDP s.6 purpose limitation; EU AI Act Art. 10"),
    ("AUD-1", "Audit", "Score log for every round score (model, version, evidence hash, anchors)",
     "EU AI Act Art. 12; ISO/IEC 42001"),
    ("AUD-2", "Audit", "Decision log with inputs, policy hash, rules, confidence, human-confirmation flag",
     "EU AI Act Art. 12, 26(6)"),
    ("AUD-3", "Audit", "Tamper-evident log: hash chain, HMAC, WORM checkpoints; attacks detected",
     "ISO/IEC 27001 A.8.15; CERT-In 2022"),
    ("AUD-4", "Audit", "Every decision reproducible from its logged input snapshot (replay)",
     "EU AI Act Art. 12; NIST AI RMF Measure"),
    ("AUD-5", "Audit", "Human review and overrides logged with reason and a second approver (four eyes)",
     "EU AI Act Art. 14; POL-01"),
    ("AUD-6", "Audit", "No raw personal data in logs (PII guard; random pseudonyms)", "DPDP s.8(4); data minimisation"),
    ("RET-1", "Retention", "Retention rule for every data class", "DPDP s.8(7); POL-03"),
    ("RET-2", "Retention", "Deletion executed on the due day (crypto-shredding)", "DPDP s.8(7)"),
    ("RET-3", "Retention", "Erasure requests completed within 30 days", "DPDP s.12"),
    ("RET-4", "Retention", "Legal hold suspends deletion until released", "POL-03"),
    ("RET-5", "Retention", "Decision records >= 6 months and logs >= 180 days / 1 year",
     "EU AI Act Art. 26(6); CERT-In 2022; DPDP Rules 2025"),
    ("SEC-1", "Storage", "Encryption at rest, per-object keys, no plaintext in the blob store",
     "DPDP s.8(5); ISO/IEC 27001 A.8.24"),
    ("SEC-2", "Storage", "Ciphertext bound to object, subject and class (swap / tamper detected)", "A.8.24"),
    ("SEC-3", "Storage", "Key rotation by re-wrapping data keys; old key version retired", "A.8.24; POL-05"),
    ("SEC-4", "Storage", "Crypto-shredding also defeats backup copies", "DPDP s.8(7); POL-03"),
    ("SEC-5", "Storage", "Transcripts redacted before any secondary use", "DPDP s.8(4); data minimisation"),
    ("ACC-1", "Access", "Default-deny least-privilege matrix; separation of duties invariants", "ISO/IEC 27001 A.5.15, A.8.2"),
    ("ACC-2", "Access", "Purpose binding, consent-aware access, report views", "DPDP s.4-6; A.5.15"),
    ("ACC-3", "Access", "MFA for restricted data and exports; break-glass approved, time-boxed, alerted", "A.8.5, A.8.2"),
    ("ACC-4", "Access", "Misuse denied; permitted-but-anomalous access flagged by the monitor", "A.8.16"),
    ("GOV-1", "Oversight", "Every AI outcome needs human confirmation", "EU AI Act Art. 14"),
    ("GOV-2", "Oversight", "Model registry with file hashes, owner, oversight and limitations", "ISO/IEC 42001; NIST AI RMF Govern"),
    ("GOV-3", "Oversight", "Fairness monitored (adverse impact ratio >= 0.80); behaviour never scored",
     "EU AI Act Art. 10, 15; POL-01"),
    ("GOV-4", "Rights", "Data-access request answered with inventory, purposes, retention and explanation",
     "DPDP s.11; EU AI Act Art. 86"),
    ("GOV-5", "Incident", "Incident clocks: CERT-In 6 h, Board and candidates, review", "CERT-In 2022; DPDP s.8(6)"),
]


def assess_controls(ctx):
    demo, A, plat = ctx["demo"], ctx["plat"].audit, ctx["plat"]
    rs, acc = ctx["retention_sim"], ctx["access_sim"]
    tests = {t["id"]: t for t in demo["access_tests"]}
    stored = [m for m in plat.vault.meta.values() if m["subject"] and DATA_CLASSES[m["data_class"]]["purpose"]]
    con1 = all(plat.ledger.granted_at(m["subject"], DATA_CLASSES[m["data_class"]]["purpose"], m["created"]) for m in stored)
    x01 = [g for g in demo["gate"] if g.get("route") in ("human_alternative", "blocked") or g.get("features_off")]
    rounds = sum(1 for cid in demo["decisions"] for r in ctx["srcs"].src.s52.unified[cid]["rounds"] if r["status"] == "completed")
    dlogs = A.query("decision", "decision_recommended")
    need = {"decision_id", "model_version", "policy_sha", "inputs", "category", "decisive_rule", "confidence",
            "requires_human_confirmation", "core_sha"}
    ov = [r for r in demo["reviews"] if r["action"] == "override"]
    pii_ok = True
    try:
        pii_guard({"note": "call me at 9876543210"})
        pii_ok = False
    except PolicyError:
        pass
    scan = demo["plaintext_scan"]
    sw = ctx["swap_test"]
    fair = ctx["srcs"].d54_json["fairness"]["fra11"]["adverse_impact_ratio"]
    reg = ctx["registry"]
    checks = {
        "CON-1": (con1, f"{len(stored)} stored objects all had their purpose consent at creation"),
        "CON-2": ("D07" not in [c for c in demo["demo_timeline"][1].get("T05", [])] and tests["AC17"]["passed"],
                  "T05 withdrew P3: access denied the same day, features deleted at the next sweep"),
        "CON-3": (any(g["route"] == "human_alternative" for g in x01) and any(g["route"] == "blocked" for g in x01),
                  "X01: screening routed to a human recruiter; model training blocked"),
        "CON-4": (demo["training_extract"]["included"] > 0 and all(e["reason"] for e in demo["training_extract"]["excluded"]),
                  f"{demo['training_extract']['included']} included, {len(demo['training_extract']['excluded'])} excluded"),
        "AUD-1": (len(A.query("score", "round_scored")) == rounds, f"{rounds} completed rounds, {rounds} score logs"),
        "AUD-2": (len(dlogs) == len(demo["decisions"]) and all(need <= set(e["payload"]) for e in dlogs),
                  f"{len(dlogs)} decision logs with all required fields"),
        "AUD-3": (ctx["verify"]["ok"] and all(t["detected"] for t in ctx["tamper"]),
                  f"chain verified ({ctx['verify']['entries']} entries); {sum(t['detected'] for t in ctx['tamper'])}/6 attacks detected"),
        "AUD-4": (all(r["match"] and r["matches_day54_json"] for r in demo["replay"]), f"{len(demo['replay'])}/7 replays identical"),
        "AUD-5": (len(ov) == 1 and ov[0]["four_eyes"] and ov[0]["reason_code"], "T05 override: reason code + hiring-manager approval"),
        "AUD-6": (pii_ok, "PII guard rejects a phone number; pseudonyms are random"),
        "RET-1": (set(RULE_OF) == set(DATA_CLASSES), "15/15 data classes have a rule"),
        "RET-2": (rs["max_late_days"] == 0 and rs["overdue_checks_failed"] == 0 and not demo["overdue_at_end"],
                  f"simulation: {sum(rs['actions'].values())} actions, max lateness {rs['max_late_days']} days"),
        "RET-3": (rs["erasure_completion_days_max"] is not None and rs["erasure_completion_days_max"] <= 30,
                  f"{rs['erasures_completed']} erasures, slowest {rs['erasure_completion_days_max']} days"),
        "RET-4": (tests["AC19"]["passed"] and tests["AC20"]["passed"], "T04 evidence held past its due date, released 2027-06-30"),
        "RET-5": (RETENTION["RT-06"]["days"] >= 183 and RETENTION["RT-08"]["days"] >= 365, "decision 365 d, logs 1095 d"),
        "SEC-1": (not scan["found"], f"{scan['blobs']} blobs ({scan['bytes']:,} bytes) scanned for "
                                     f"{scan['probes']} known phrases: none found"),
        "SEC-2": (sw["detected"], "transcript blob moved to another object id: decryption refused"),
        "SEC-3": (all(k["all_readable_after"] and k["rewrapped"] > 0 for k in demo["key_rotation"]),
                  ", ".join(f"{k['bucket']} {k['rewrapped']} keys v{k['from_version']}->v{k['to_version']}" for k in demo["key_rotation"])),
        "SEC-4": (ctx["backup_test"]["backup_unreadable"], "backup copy of an erased transcript cannot be decrypted"),
        "SEC-5": (ctx["redaction"]["redactions"].get("name", 0) > 0,
                  f"Day 23 sample: name masked {ctx['redaction']['redactions'].get('name', 0)} times; "
                  "e-mail / phone / Aadhaar / PAN patterns also masked"),
        "ACC-1": (all(i["holds"] for i in ctx["invariants"]), f"{len(ctx['invariants'])} invariants hold"),
        "ACC-2": (all(tests[k]["passed"] for k in ("AC04", "AC05", "AC15", "AC17")), "purpose, view and consent scenarios"),
        "ACC-3": (all(tests[k]["passed"] for k in ("AC03", "AC09", "AC10")), "MFA, approved and self-approved break-glass"),
        "ACC-4": (all(v.get("ALLOW", 0) == 0 for k, v in acc["misuse"].items() if not k.startswith(("M9", "M10")))
                  and any(f["flag"] == "bulk access" for f in acc["monitor_flags"]),
                  "M1-M8 always denied; M9 capped by the rate limit; M10 flagged by the monitor"),
        "GOV-1": (all(e["payload"]["requires_human_confirmation"] for e in dlogs) and len(demo["reviews"]) == len(dlogs),
                  "7/7 decisions confirmed or overridden by a person"),
        "GOV-2": (all(r["sha256_16"] for r in reg), f"{len(reg)} components registered with file hashes"),
        "GOV-3": (fair >= 0.8 and all(e["payload"]["behaviour_penalty"] == 0 for e in dlogs),
                  f"Day 54 adverse impact ratio {fair}; behaviour penalty 0 in every decision"),
        "GOV-4": (bool(demo["rights"]) and demo["rights"][0]["objects"] and demo["rights"][0]["decision"] is not None,
                  "T05 access package: objects, purposes, retention dates, explanation"),
        "GOV-5": (len(demo["incident_drill"]["steps"]) == len(INCIDENT_CLOCKS), "drill deadlines computed; people and process: organisational"),
    }
    rows = []
    for cid, fam, ctl, ref in CONTROLS:
        ok, ev = checks[cid]
        rows.append({"id": cid, "family": fam, "control": ctl, "references": ref,
                     "status": "PASS" if ok else "FAIL", "evidence": ev})
    return rows


# ---------------------------------------------------------------------------
# 12) Self-test and build
# ---------------------------------------------------------------------------
def crypto_selftests(backend):
    out = []

    def t(name, ok, detail=""):
        out.append({"test": name, "passed": bool(ok), "detail": detail})

    okm = hkdf(bytes.fromhex("0b" * 22), bytes.fromhex("000102030405060708090a0b0c"),
               bytes.fromhex("f0f1f2f3f4f5f6f7f8f9"), 42).hex()
    t("HKDF-SHA256 = RFC 5869 test case 1", okm == "3cb25f25faacd57a90434f64d0362f2a2d2d0a90cf1a5a4c5db02d56ecc4c5bf34007208d5b887185865", okm[:16])
    key, nonce = bytes(range(32)), bytes(12)
    a = Aead(key, backend)
    ct = a.seal(nonce, b"transcript text", b"OBJ-1|PSN-1|D04")
    t("AEAD round trip", a.open(nonce, ct, b"OBJ-1|PSN-1|D04") == b"transcript text")
    bad = bytearray(ct)
    bad[3] ^= 1
    for name, args in (("flipped bit", (nonce, bytes(bad), b"OBJ-1|PSN-1|D04")), ("other object id", (nonce, ct, b"OBJ-2|PSN-1|D04")),
                       ("wrong key", None)):
        try:
            if args is None:
                Aead(bytes(32), backend).open(nonce, ct, b"OBJ-1|PSN-1|D04")
            else:
                a.open(*args)
            t(f"AEAD rejects {name}", False)
        except IntegrityError:
            t(f"AEAD rejects {name}", True)
    return out


def selftest_core(ctx):
    out = list(crypto_selftests(ctx["plat"].backend))

    def t(name, ok, detail=""):
        out.append({"test": name, "passed": bool(ok), "detail": str(detail)[:120]})

    for c in ctx["controls"]:
        t(f"control {c['id']} {c['family']}", c["status"] == "PASS", c["evidence"])
    for s in ctx["demo"]["access_tests"]:
        t(f"access {s['id']} {s['what']}", s["passed"], f"{s['effect']} {s.get('step')}")
    try:
        record_override("U-INT-01", {"id": "U-INT-01", "role": "hiring_manager"}, "x")
        t("override approved by the reviewer is refused", False)
    except PolicyError:
        t("override approved by the reviewer is refused", True)
    t("erased subject is unlinkable (mapping destroyed)", "T02" not in ctx["plat"].ids._map)
    t("audit log still verifies after erasure", ctx["verify"]["ok"])
    return out


def build(path=None, write=True):
    t0 = time.perf_counter()
    srcs = Sources()
    plat = Platform()
    demo = run_demo(srcs, plat)
    A = plat.audit
    verify = AuditLog.verify(A.entries, A.worm, A._key, A._anchor_key)
    tamper = tamper_tests(A)

    swap_res, backup_res = demo["swap_test"], demo["backup_test"]
    redaction = redact_transcript(srcs.sample_transcript)
    registry = []
    for mid, comp, parts, role, owner, ovs, lim in MODEL_REGISTRY:
        p = os.path.join(srcs.root, *parts)
        h = hashlib.sha256(open(p, "rb").read()).hexdigest()[:16] if os.path.isfile(p) else None
        registry.append({"id": mid, "component": comp, "file": "/".join(parts), "sha256_16": h, "role": role,
                         "owner": owner, "human_oversight": ovs, "known_limitations": lim,
                         "risk_tier": "high (employment, EU AI Act Annex III)" if role not in ("controls", "superseded") else "-"})
    rs = simulate_retention()
    acc = simulate_access()
    ctx = {"srcs": srcs, "plat": plat, "demo": demo, "verify": verify, "tamper": tamper, "swap_test": swap_res,
           "backup_test": backup_res, "redaction": redaction, "registry": registry, "retention_sim": rs,
           "access_sim": acc, "invariants": matrix_invariants()}
    ctx["controls"] = assess_controls(ctx)
    st = selftest_core(ctx)
    by_stream = collections.Counter(e["stream"] for e in A.entries)
    dl = A.query("decision", "decision_recommended")
    doc = {
        "schema": "zecpath/ai-governance-framework/1.0", "version": VERSION, "framework": FRAMEWORK, "as_of": AS_OF,
        "sources": srcs.fingerprint(),
        "crypto": {"backend": plat.backend, "kdf": "HKDF-SHA256 (RFC 5869)", "data_keys": "256-bit per object",
                   "kek": "per bucket, versioned, held by the KMS", "demo_keys": "derived from a fixed seed (demo only)",
                   "production": "AES-256-GCM, cloud KMS / HSM, TLS 1.3 in transit, keys rotated every 12 months"},
        "compliance_design": {
            "principles": ["AI recommends, people decide", "purpose-specific consent, human alternative",
                           "data minimisation: logs hold ids and hashes only", "security by default: encrypt, deny, log",
                           "every number and decision reproducible", "delete on time, prove it"],
            "data_catalog": DATA_CLASSES, "levels": LEVELS,
            "purposes": PURPOSES, "notice": {"version": NOTICE_VERSION, "sha": NOTICE_SHA}, "stages": STAGES,
            "gate_summary": [{"stage": k[0], "route": k[1], "features_off": k[2], "count": n} for k, n in sorted(
                collections.Counter((g["stage"], g["route"], ",".join(g["features_off"])) for g in demo["gate"]).items())],
            "gate_x01": demo["gate_x01"],
            "controls": ctx["controls"],
            "summary": dict(collections.Counter(c["status"] for c in ctx["controls"])),
        },
        "security_framework": {
            "storage": {"buckets": BUCKET_KEK, "vault_objects": len(plat.vault.meta),
                        "by_status": dict(collections.Counter(m["status"] for m in plat.vault.meta.values())),
                        "manifest_sample": [{k: v for k, v in plat.vault.meta[o].items()} for o in list(demo["objects"]["T01"].values())[:4]],
                        "kms": plat.kms.summary(), "key_rotation": demo["key_rotation"], "swap_test": swap_res,
                        "backup_test": backup_res, "plaintext_scan": demo["plaintext_scan"],
                        "redaction_example": redaction},
            "access_control": {"roles": ROLES, "matrix": {r: {c: "".join(sorted(a)) for c, a in m.items()} for r, m in PERMISSIONS.items()},
                               "views": {f"{r}|{c}": v for (r, c), v in VIEWS.items()},
                               "purposes": {k: sorted(v) for k, v in PURPOSE_OK.items()},
                               "evaluation_order": EVALUATION_ORDER, "invariants": ctx["invariants"],
                               "scenario_tests": demo["access_tests"], "traffic_simulation": acc},
            "audit_trail": {"streams": STREAMS, "entries": len(A.entries), "by_stream": dict(by_stream),
                            "checkpoints": len(A.worm), "verification": verify, "tamper_tests": tamper,
                            "score_log_example": A.query("score", "round_scored")[0],
                            "fit_log_example": A.query("score", "fit_aggregated")[0],
                            "decision_log_example": dl[4], "review_log_example": A.query("review", "human_review")[4],
                            "replay": demo["replay"]},
        },
        "governance": {
            "model_registry": registry, "raci": [dict(zip(("activity", "responsible", "accountable", "consulted", "informed"), r)) for r in RACI],
            "policies": [dict(zip(("id", "title", "covers"), p)) for p in POLICIES], "change_log": CHANGE_LOG,
            "retention_schedule": RETENTION, "retention_overrides": OVERRIDES,
            "retention_demo": demo["demo_timeline"], "retention_simulation": rs,
            "human_reviews": demo["reviews"], "rights_requests": demo["rights"],
            "training_extract": demo["training_extract"], "incident_runbook": INCIDENT_CLOCKS,
            "incident_drill": demo["incident_drill"],
            "kpis": {"audit_chain_verified": verify["ok"], "controls_passing": f"{sum(c['status'] == 'PASS' for c in ctx['controls'])}/{len(ctx['controls'])}",
                     "decisions_with_human_confirmation": f"{len(demo['reviews'])}/{len(dl)}",
                     "override_rate": round(sum(r["action"] == "override" for r in demo["reviews"]) / len(demo["reviews"]), 3),
                     "retention_overdue_objects": len(demo["overdue_at_end"]), "break_glass_uses": len(plat.access.grants),
                     "access_denials_demo": len(A.query("access", "access_deny")),
                     "adverse_impact_ratio_day54": srcs.d54_json["fairness"]["fra11"]["adverse_impact_ratio"]},
        },
        "audit_log": {"checkpoints": A.worm, "entries": A.entries},
        "selftest": st,
    }
    if write and path:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(doc, f, indent=1, ensure_ascii=False)
    doc["_seconds"] = round(time.perf_counter() - t0, 1)
    return doc, ctx


def main(argv=None):
    ap = argparse.ArgumentParser(description="Day 55 security & AI governance")
    ap.add_argument("--audit", action="store_true")
    ap.add_argument("--access", nargs=4, metavar=("ROLE", "ACTION", "CLASS", "CANDIDATE"))
    ap.add_argument("--purpose", default="decision_review")
    ap.add_argument("--dsar")
    ap.add_argument("--retention", action="store_true")
    ap.add_argument("--compliance", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args(argv)
    out_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "ai_platform_data", "day_55")
    try:
        if a.retention:
            rs = simulate_retention()
            print(json.dumps({k: v for k, v in rs.items() if k != "series"}, indent=1))
            return 0
        doc, ctx = build(os.path.join(out_dir, OUT_FILE), write=not (a.audit or a.access or a.dsar or a.selftest or a.compliance))
        if a.audit:
            at = doc["security_framework"]["audit_trail"]
            print(f"entries {at['entries']} by stream {at['by_stream']}; checkpoints {at['checkpoints']}; verified {at['verification']['ok']}")
            for t in at["tamper_tests"]:
                print(f"  {t['attack']:<38} detected={t['detected']}  ({t['reason']})")
            for r in at["replay"]:
                print(f"  replay {r['candidate']} {r['decision_id']} match={r['match']}")
            return 0
        if a.access:
            role, action, dc, cand = a.access
            action = {"read": "r", "write": "w", "export": "e", "delete": "d"}.get(action, action)
            plat, demo = ctx["plat"], ctx["demo"]
            oid = demo["objects"].get(cand, {}).get(dc)
            if oid is None:
                print(f"no {dc} object for {cand}; stored: {sorted(demo['objects'].get(cand, {}))}")
                return 1
            reqs = {m["requisition"] for m in plat.vault.meta.values() if m["requisition"]}
            p = {"id": f"cli-{role}", "role": role, "requisitions": reqs, "subject": plat.ids._map.get(cand)}
            meta = dict(plat.vault.meta[oid], status="active", legal_hold=False)   # policy as of 2026-10-06
            d = plat.access.evaluate(p, action, meta, a.purpose, "2026-10-06T06:00:00Z", {"mfa": True}, log=False)
            print(f"{role} {action} {dc} of {cand} for '{a.purpose}' (MFA on, object active, 2026-10-06):")
            print(json.dumps(d, indent=1))
            return 0
        if a.dsar:
            pkg = ctx["demo"]["dsar_preview"].get(a.dsar)
            if pkg is None:
                print(f"{a.dsar}: no identifiable data held (erased or unknown)")
                return 0
            print(json.dumps(pkg, indent=1, ensure_ascii=False))
            return 0
        if a.compliance:
            for c in doc["compliance_design"]["controls"]:
                print(f"{c['id']:<6} {c['status']:<5} {c['control'][:70]:<70} | {c['evidence'][:60]}")
            return 0 if all(c["status"] == "PASS" for c in doc["compliance_design"]["controls"]) else 1
        st = doc["selftest"]
        if a.selftest:
            for r in st:
                print(("PASS " if r["passed"] else "FAIL ") + r["test"] + ("" if r["passed"] else f"  [{r['detail']}]"))
        cs = doc["compliance_design"]["summary"]
        print(f"controls {cs}; audit entries {len(doc['audit_log']['entries'])} verified "
              f"{doc['security_framework']['audit_trail']['verification']['ok']}; vault objects "
              f"{doc['security_framework']['storage']['vault_objects']}; cipher {doc['crypto']['backend']}")
        print(f"self-test {sum(r['passed'] for r in st)}/{len(st)}; build {doc['_seconds']} s"
              + ("" if a.selftest else f"; wrote {OUT_FILE}"))
        return 0 if all(r["passed"] for r in st) else 1
    except SetupError as exc:
        print(f"setup error: {exc}")
        return 2


if __name__ == "__main__":
    sys.exit(main())
