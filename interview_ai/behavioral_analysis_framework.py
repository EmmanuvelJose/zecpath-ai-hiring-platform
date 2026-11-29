"""
Day 48 - Behavioral AI Research & Design
========================================
Zecpath AI Recruitment Platform: understands candidate behavior during the Day 46/47 technical
interview from observable webcam signals, without judging emotion, personality, honesty or ability.

One file covers the three Day 48 deliverables:

  1) Behavioral AI design           -> SIGNALS, INDICATORS, POLICY, FRAME_FIELDS, DATA_FLOW
       Research catalogue of the four signal families (eye movement and gaze stability, head movement,
       facial engagement, attention patterns): how each is measured from a webcam, what it can and
       cannot tell, its confounds and research basis; the measurable indicators (focus level,
       distraction frequency, nervous gestures); the non-invasive policy (features computed on the
       device, no video leaves it, no emotion or identity inference, decision weight 0).
  2) Signal-to-score mapping model  -> MAPPING, DIMENSIONS, map_value(), score_session()
       Six layers: frames -> quality gate -> personal calibration -> events (fixations, look-aways,
       head turns, nods, blinks, self-touch) -> indicators -> 0-100 sub-scores through anchored
       piecewise-linear curves -> Focus, Engagement and Composure dimensions with a confidence and an
       80% interval; abstains when the video cannot support a score.
  3) Behavioral analysis framework  -> BehaviorAnalyzer, INSIGHT_RULES, attention_pattern(),
       build_behavior_report(), Day 46 behavior_note hooks, Day 49 hand-off
       Insights with evidence and plain wording, per-question notes, a fixed report format with a
       JSON Schema, and an interview packet that sits next to the Day 47 technical report without
       changing it.

There is no camera data in this repository, so the evidence comes from a frame-level simulator with a
known hidden state (focused, thinking, glance, distracted, away, reading off-screen) and ten behaviour
profiles, including the ones that must not be penalised (thinkers, low eye contact, camera offset).
Real recordings can be analysed with --frames (a CSV of the per-frame features defined in FRAME_FIELDS).

Day 47 (and through it Day 46) is loaded by path and never modified. Pure standard library.

Usage
-----
  python behavioral_analysis_framework.py                    # build -> behavioral_signal_model.json
  python behavioral_analysis_framework.py --analyze P02 --minutes 15 --seed 3
  python behavioral_analysis_framework.py --report T03       # behaviour report for a Day 46/47 demo candidate
  python behavioral_analysis_framework.py --export-frames P04 sample.csv
  python behavioral_analysis_framework.py --frames sample.csv
  python behavioral_analysis_framework.py --signals | --mapping | --validate 8 | --selftest

Exit codes: 0 success, 1 a self-test or validation check failed, 2 setup error.
"""
import argparse
import csv
import hashlib
import importlib.util
import json
import math
import os
import random
import statistics
import sys

VERSION = "1.0.0"
OUT_FILE = "behavioral_signal_model.json"
SCHEMA_ID = "zecpath/behavioral-report/1.0"
MODEL_VERSION = "BSM-1.0"
DAY47_FILE = ("interview_ai", "technical_scoring_engine.py")


class SetupError(RuntimeError):
    pass


def _find_root():
    here = os.path.dirname(os.path.abspath(__file__))
    for c in (here, os.path.dirname(here), os.path.dirname(os.path.dirname(here)), os.getcwd()):
        if os.path.isfile(os.path.join(c, *DAY47_FILE)):
            return c
    raise SetupError("Day 47 technical_scoring_engine.py not found (expected under 'interview_ai/')")


def _load_day47():
    path = os.path.join(_find_root(), *DAY47_FILE)
    spec = importlib.util.spec_from_file_location("zecpath_day47", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["zecpath_day47"] = mod
    spec.loader.exec_module(mod)
    mod.__path_used__ = path
    return mod


try:
    d47 = _load_day47()
except SetupError as _exc:
    print(f"setup error: {_exc}")
    sys.exit(2)

d46 = d47.d46
AS_OF = d46.AS_OF


# ---------------------------------------------------------------------------
# 1) Research: the signal catalogue
# ---------------------------------------------------------------------------
SIGNALS = {
    "gaze": {
        "name": "Eye movement and gaze stability",
        "measured_by": "iris and eye-corner landmarks + head pose -> gaze angle on the screen plane (deg); "
                       "fixations and saccades by a velocity threshold (I-VT); dispersion inside fixations",
        "frame_features": ["gx", "gy", "conf"],
        "can_indicate": ["where visual attention is directed (screen vs elsewhere)",
                         "how long and how often the candidate looks away", "steadiness of looking"],
        "cannot_indicate": ["honesty", "confidence", "competence", "what the candidate is thinking"],
        "confounds": ["looking away while thinking is normal and helps recall",
                      "eye-contact norms differ by culture and by neurotype (e.g. autistic candidates)",
                      "webcam gaze error is 2-4 deg, worse with glasses, glare and low light",
                      "camera placed off the screen shifts every gaze angle"],
        "research": ["Salvucci & Goldberg 2000 (I-VT fixation identification)",
                     "Glenberg, Schroeder & Robertson 1998; Doherty-Sneddon & Phelps 2005 (gaze aversion "
                     "supports thinking)", "McCarthy et al. 2006 (cultural display rules in thinking gaze)",
                     "Senju & Johnson 2009 (atypical eye contact in autism)",
                     "Papoutsaki et al. 2016 (webcam eye tracking accuracy)",
                     "Holmqvist et al. 2011 (fixation dispersion, BCEA)"],
    },
    "head": {
        "name": "Head movement",
        "measured_by": "yaw, pitch and roll from face landmarks (PnP fit); head turns, angular speed, "
                       "high-frequency jitter, nod cycles in pitch",
        "frame_features": ["yaw", "pitch", "roll"],
        "can_indicate": ["turning away from the screen", "nodding while listening (back-channel)",
                         "restless movement (fidgeting)"],
        "cannot_indicate": ["agreement or disagreement", "interest or boredom by itself"],
        "confounds": ["tics, tremor and some disabilities", "a second monitor or notes placed to the side",
                      "nodding is a cultural back-channel, absent in many speakers"],
        "research": ["Murphy-Chutorian & Trivedi 2009 (head pose estimation survey)",
                     "McClave 2000 (functions of head movements in speech)",
                     "Yngve 1970 (back-channel responses)"],
    },
    "face": {
        "name": "Facial engagement",
        "measured_by": "face presence, landmark motion energy (expressivity, not emotion), mouth activity "
                       "aligned with speech, eye aspect ratio for blinks",
        "frame_features": ["face", "expr", "ear", "vad"],
        "can_indicate": ["being present and facing the interview", "facial activity rising or flattening "
                         "against the candidate's own start", "blink rate against phase norms"],
        "cannot_indicate": ["emotions (happiness, anxiety, boredom)", "personality", "truthfulness"],
        "confounds": ["facial movements do not map reliably to emotions",
                      "facial paralysis, Parkinson's, masks, beards and lighting change expressivity",
                      "blink rate rises with speaking, dry eyes and contact lenses"],
        "research": ["Ekman & Friesen 1978 (FACS action units)", "Barrett et al. 2019 (emotion cannot be "
                     "reliably inferred from facial movements)", "Soukupova & Cech 2016 (eye aspect ratio)",
                     "Bentivoglio et al. 1997 (blink rate: rest 17/min, conversation 26/min, reading 4.5/min)",
                     "Kartynnik et al. 2019 (on-device face mesh)"],
    },
    "attention": {
        "name": "Attention patterns",
        "measured_by": "gaze, head and presence combined over time and against the interview phase "
                       "(listening, thinking, answering): on-task ratio, distraction episodes, trend, recovery",
        "frame_features": ["phase", "t"],
        "can_indicate": ["sustained vs intermittent attention", "attention fading late in the session",
                         "settling in after a nervous start", "where in the interview attention dropped"],
        "cannot_indicate": ["motivation", "job performance"],
        "confounds": ["a noisy home environment, children, deliveries", "session length and fatigue",
                      "connection problems"],
        "research": ["Mackworth 1948 (vigilance decrement)", "Kendon 1967 (gaze shifts while speaking)"],
    },
}

GESTURES = {
    "self_touch": {"what": "hand at the face or hair for >= 0.5 s (self-adaptor)",
                   "research": "Ekman & Friesen 1969 (adaptors)"},
    "blink_excess": {"what": "blink rate / phase norm (listen 20, think 18, answer 26 per min)",
                     "research": "Bentivoglio et al. 1997"},
    "fidget": {"what": "median frame-to-frame head speed (deg/s) / calm norm", "research": "head pose jitter"},
}

FRAME_FIELDS = {
    "t": "seconds since session start", "phase": "listen | think | answer | other | pause (from the Day 46 timeline)",
    "face": "1 face detected, 0 no face", "conf": "landmark confidence 0-1", "yaw": "head yaw deg (+ right)",
    "pitch": "head pitch deg (+ up)", "roll": "head roll deg", "gx": "gaze angle on screen plane, x deg",
    "gy": "gaze angle, y deg", "ear": "eye aspect ratio (open ~0.3)", "hand": "1 hand at face",
    "expr": "landmark motion energy 0-1 (expressivity)", "vad": "1 candidate speaking (audio VAD)",
    "lum": "frame luminance 0-1",
}

INDICATORS = {
    "focus_level": {
        "definition": "share of observed time not inside a distraction episode, combined with distraction "
                      "rate and gaze steadiness (Focus dimension, 0-100)",
        "formula": "Focus = 0.50 m(F1 on-task ratio) + 0.30 m(F2 distractions/10 min) + 0.20 m(F3 gaze dispersion z)"},
    "distraction_frequency": {
        "definition": "look-away, head-turn or out-of-frame episodes long enough to be more than a glance, "
                      "per 10 minutes of observed time; thresholds depend on the phase",
        "formula": "episode = off-screen run >= 0.5 s (gaps <= 0.3 s merged); distraction when duration >= "
                   "listen 2.0 s, answer 3.5 s, think 10 s; head turn > 30 deg or no face >= 2 s in any phase"},
    "nervous_gestures": {
        "definition": "self-touch per minute, blink excess against the phase norm, head fidget against the "
                      "calm norm; reported as context with decision weight 0",
        "formula": "Composure = mean(m(N1 touches/min), m(N2 blink ratio), m(N3 fidget ratio))"},
}

# Phase-aware thresholds and fixed constants of the detectors.
DETECT = {
    "fps": 10, "min_conf": 0.5, "min_lum": 0.15, "cone_deg": [18.0, 13.0], "cone_sd_mult": 2.2, "cone_max": [26.0, 18.0],
    "episode_min_s": 0.5, "merge_gap_s": 0.3, "distraction_s": {"listen": 2.0, "answer": 3.5, "think": 10.0, "other": 2.0},
    "hard_distraction_s": 2.0, "head_turn_deg": 30.0, "ivt_deg_s": 40.0, "calibration_s": 180.0,
    "blink_ear_ratio": 0.6, "blink_max_frames": 4, "touch_min_s": 0.5, "nod_amp_deg": 3.0,
    "blink_norm": {"listen": 20.0, "think": 18.0, "answer": 26.0, "other": 20.0},
    "fidget_norm_deg_s": 15.0, "window_s": 30, "window_min_quality": 0.5,
    "abstain": {"coverage": 0.5, "windows": 6}, "reading": {"min_episode_s": 3.0, "sweep_drop_deg": 6.0,
                                                             "sweeps_per_episode": 2, "episodes": 3, "spread_deg": 6.0},
}


# ---------------------------------------------------------------------------
# 2) Signal-to-score mapping model
# ---------------------------------------------------------------------------
# indicator -> anchored piecewise-linear curve (x, score 0-100); between anchors linear, outside clamped.
MAPPING = {
    "F1": {"dimension": "focus", "weight": 0.50, "indicator": "on_task_ratio", "unit": "share of observed time",
           "baseline": "absolute", "anchors": [(0.60, 0), (0.80, 50), (0.92, 80), (0.98, 100)],
           "why": "time inside distraction episodes is the most direct measure of lost focus"},
    "F2": {"dimension": "focus", "weight": 0.30, "indicator": "distractions_per_10min", "unit": "episodes / 10 min",
           "baseline": "absolute", "anchors": [(0, 100), (1, 90), (3, 65), (6, 30), (10, 0)],
           "why": "many short breaks of attention matter even when the total time is small"},
    "F3": {"dimension": "focus", "weight": 0.20, "indicator": "gaze_dispersion_z", "unit": "z vs own calibration",
           "baseline": "personal", "anchors": [(0.0, 100), (1.0, 85), (2.0, 60), (4.0, 20)],
           "why": "steadiness relative to the candidate's own start removes tracker noise, glasses and style"},
    "E1": {"dimension": "engagement", "weight": 0.25, "indicator": "face_presence", "unit": "share of observed time",
           "baseline": "absolute", "anchors": [(0.70, 0), (0.90, 60), (0.98, 100)],
           "why": "being in front of the interview is the precondition for everything else"},
    "E2": {"dimension": "engagement", "weight": 0.35, "indicator": "listen_on_screen", "unit": "share of listening time",
           "baseline": "personal cone", "anchors": [(0.50, 0), (0.75, 60), (0.90, 100)],
           "why": "orientation to the screen while the question is asked"},
    "E3": {"dimension": "engagement", "weight": 0.20, "indicator": "expressivity_retention", "unit": "last third / own start",
           "baseline": "personal", "anchors": [(0.40, 20), (0.80, 80), (1.00, 100)],
           "why": "facial activity flattening against the candidate's own start; never compared across people"},
    "E4": {"dimension": "engagement", "weight": 0.20, "indicator": "nods_per_listen_min", "unit": "nods / listening min",
           "baseline": "absolute (floor 50)", "anchors": [(0.0, 50), (0.5, 75), (1.5, 100)],
           "why": "back-channel nods add engagement; their absence only costs half (cultural variation)"},
    "N1": {"dimension": "composure", "weight": 1 / 3, "indicator": "self_touch_per_min", "unit": "touches / min",
           "baseline": "absolute", "anchors": [(0.0, 100), (0.5, 80), (1.5, 50), (3.0, 20)],
           "why": "self-adaptors are common under stress; context only"},
    "N2": {"dimension": "composure", "weight": 1 / 3, "indicator": "blink_ratio", "unit": "rate / phase norm",
           "baseline": "population norm by phase", "anchors": [(1.0, 100), (1.5, 70), (2.0, 40), (3.0, 10)],
           "why": "blink rate rises with arousal and load; speaking raises it, so the norm is per phase"},
    "N3": {"dimension": "composure", "weight": 1 / 3, "indicator": "fidget_ratio", "unit": "head speed / calm norm",
           "baseline": "population norm", "anchors": [(1.0, 100), (1.5, 70), (2.5, 30), (4.0, 0)],
           "why": "restless head movement; tics and tremor are declared accommodations that switch it off"},
}

DIMENSIONS = {
    "focus": {"name": "Focus", "in_index": 0.6,
              "meaning": "attention stayed on the interview: few and short look-aways beyond normal thinking"},
    "engagement": {"name": "Engagement", "in_index": 0.4,
                   "meaning": "present, oriented to the screen while listening, facial activity kept up"},
    "composure": {"name": "Composure", "in_index": 0.0,
                  "meaning": "few visible nervous gestures; reported as context, never part of the index"},
}

INDEX_BANDS = [(80, "Consistently engaged"), (65, "Generally engaged"), (50, "Variable engagement"),
               (0, "Frequently disengaged")]

POLICY = {
    "decision_weight": 0.0,
    "principles": [
        ("On-device features", "landmarks and the 14 frame features are computed in the browser; video and "
                               "images never leave the device, only 30-second window summaries are uploaded"),
        ("Behaviour, not inner states", "the model reports where the face points, how often and how long; it never "
                                        "labels emotion, personality, honesty or ability"),
        ("No identity", "no face embedding or recognition; the features cannot re-identify a person"),
        ("Own baseline", "gaze centre, eye-contact spread and expressivity are measured against the candidate's "
                         "own first minutes, so camera placement, glasses and style are not penalised"),
        ("Thinking is allowed", "looking away while thinking or speaking is normal: thresholds are per phase"),
        ("Abstain over guessing", "with poor video (coverage < 50% or < 6 usable windows) no score is produced"),
        ("Advisory only", "decision weight 0: the index never changes the Day 47 technical score or the "
                          "recommendation; it informs support (pace, breaks) and the reviewer's context"),
        ("Consent and choice", "behaviour analysis is opt-in; declining switches it off with no effect on "
                               "the interview or its outcome"),
        ("Accommodations", "declared conditions switch indicators off (tics -> fidget, low vision or strabismus "
                           "-> gaze, facial paralysis -> expressivity)"),
        ("Transparency", "the candidate can see their behaviour summary and the plain-language insights"),
        ("Retention", "frame features are discarded at session end; window summaries kept 30 days"),
        ("Integrity is separate", "reading-like off-screen gaze is handed to Day 49 for human review; "
                                  "Day 48 does not judge it"),
    ],
    "never": ["emotion recognition", "lie or deception detection", "personality inference", "identity or "
             "demographic inference", "penalising nervousness", "ranking candidates by behaviour"],
    "law": ["EU AI Act (Reg. 2024/1689) Art. 5(1)(f): emotion recognition in the workplace, including "
            "recruitment, is prohibited; Annex III(4): recruitment AI is high-risk",
            "GDPR Art. 9 (biometric data) and Art. 22 (solely automated decisions); India DPDP Act 2023 (consent, "
            "purpose limitation)", "Illinois AI Video Interview Act (820 ILCS 42): notice, explanation, consent, "
            "deletion on request", "NYC Local Law 144: bias audit for automated employment decision tools"],
    "change_control": "a decision weight above 0 needs an adverse-impact study (Day 15 four-fifths rule), "
                      "the Day 43 ethics review and legal sign-off; it is not allowed where emotion or "
                      "biometric rules forbid it",
}

DATA_FLOW = [
    ("Camera frames 30 fps", "device", "never uploaded, never stored"),
    ("Face landmarks + iris + pose", "device", "on-device model; dropped each frame"),
    ("14 frame features at 10 Hz", "device", "session memory only"),
    ("Events + 30-s window summaries", "device -> server", "about 40 numbers per window; 30 days"),
    ("Indicators, scores, insights", "server", "behaviour report; 30 days, candidate can view"),
    ("Per-question notes", "server -> Day 46 FSM", "behavior_note event, logged only"),
]


def map_value(code, x):
    """Anchored piecewise-linear signal-to-score curve (clamped at both ends)."""
    a = MAPPING[code]["anchors"]
    if x is None:
        return None
    if x <= a[0][0]:
        return float(a[0][1])
    for (x0, y0), (x1, y1) in zip(a, a[1:]):
        if x <= x1:
            return y0 + (y1 - y0) * (x - x0) / (x1 - x0)
    return float(a[-1][1])


def _r(x, n=3):
    return None if x is None else round(x, n)


def _clip(x, lo=0.0, hi=1.0):
    return max(lo, min(hi, x))


def _rng(key):
    return random.Random(int(hashlib.sha256(str(key).encode()).hexdigest()[:12], 16))


def _median(xs, default=0.0):
    return statistics.median(xs) if xs else default


def _mad(xs):
    if len(xs) < 3:
        return 0.0
    m = statistics.median(xs)
    return 1.4826 * statistics.median([abs(x - m) for x in xs])


# ---------------------------------------------------------------------------
# 3) Frame simulator with a known hidden state (the evidence; no camera data exists here)
# ---------------------------------------------------------------------------
STATES = ("on", "think", "glance", "distract", "away", "read")
OFF_TASK = ("distract", "away", "read")

BASE = {"on_spread": (12.0, 7.0), "noise": 1.5, "bias": (0.0, 0.0), "dropout": 0.02, "conf": 0.9, "lum": 0.6,
        "glance_rate": {"listen": 0.6, "think": 0.4, "answer": 1.2, "other": 0.6},
        "think_prob": 0.55, "think_dur": (1.0, 4.0), "answer_aversion": 1.0, "aversion_dur": (0.8, 2.5),
        "distract_rate": 0.08, "distract_dur": (4.0, 12.0), "away_share": 0.2, "read_rate": 0.0,
        "blink_mult": 1.0, "touch_rate": 0.15, "fidget": 1.0, "nod_rate": 1.2, "expr": 0.45,
        "nervous_first_third": 1.0, "fade": 0.0, "expr_fade": 0.0, "ear": 0.30}

PROFILES = {
    "P01": ("Focused", {}),
    "P02": ("Thinker (long thinking gaze)", {"think_prob": 0.95, "think_dur": (4.0, 9.0), "answer_aversion": 3.0,
                                              "aversion_dur": (1.5, 3.2)}),
    "P03": ("Distracted environment", {"distract_rate": 0.9, "distract_dur": (4.0, 16.0), "away_share": 0.35}),
    "P04": ("Nervous start, settles", {"touch_rate": 0.5, "blink_mult": 1.25, "fidget": 1.6,
                                         "nervous_first_third": 2.6}),
    "P05": ("Fading attention", {"distract_rate": 0.12, "fade": 7.0, "expr_fade": 0.55}),
    "P06": ("Glasses glare / noisy tracker", {"noise": 3.2, "dropout": 0.18, "conf": 0.72}),
    "P07": ("Camera beside the screen", {"bias": (14.0, -4.0)}),
    "P08": ("Low eye-contact style", {"on_spread": (15.0, 10.0), "glance_rate": {"listen": 3.0, "think": 2.0,
                                                                                 "answer": 4.0, "other": 3.0},
                                      "nod_rate": 0.0, "expr": 0.3}),
    "P09": ("Reads from a second screen", {"read_rate": 0.55}),
    "P10": ("Poor video (dark room)", {"dropout": 0.62, "conf": 0.45, "lum": 0.12, "noise": 3.5}),
}


def profile_params(pid, seed=0):
    """Profile parameters with per-seed variation so that true attention varies within a profile."""
    p = dict(BASE)
    p.update(PROFILES[pid][1])
    r = _rng(f"var|{pid}|{seed}")
    p["distract_rate"] = p["distract_rate"] * math.exp(r.gauss(0, 0.45))
    if pid not in ("P03", "P05"):
        p["distract_rate"] *= r.choice((0.0, 0.5, 1.0, 2.0, 3.0))
    p["ear"] = BASE["ear"] + r.uniform(-0.04, 0.04)
    p["expr"] = p["expr"] * r.uniform(0.8, 1.2)
    return p


def synthetic_timeline(minutes, seed):
    """Interview-like phases: a 60-s introduction, then questions (listen, think, answer)."""
    r = _rng(f"tl|{seed}")
    tl, t, end = [("listen", 0.0, 20.0, "INTRO"), ("answer", 20.0, 60.0, "INTRO")], 60.0, minutes * 60.0
    q = 0
    while t < end - 30:
        q += 1
        L, T, A = r.uniform(10, 25), r.uniform(3, 12), r.uniform(40, 110)
        for ph, d in (("listen", L), ("think", T), ("answer", A)):
            tl.append((ph, t, min(end, t + d), f"Q{q}"))
            t += d
        tl.append(("other", t, t + 3.0, f"Q{q}"))
        t += 3.0
    return [x for x in tl if x[1] < end]


def timeline_from_records(res, seed):
    """Phases from a Day 46 session: each record [t0, t] becomes listen / think / answer; gaps between
    records are 'other', or 'pause' (a disconnect or break, excluded) when longer than a minute."""
    r = _rng(f"tlr|{seed}")
    listen_s = {"intro": 15, "experience": 16, "conceptual": 12, "scenario": 24, "wrap": 10}
    tl, prev = [], 0.0
    for rec in res["records"]:
        a, b = rec["t0"] * 60.0, rec["t"] * 60.0
        if a - prev > 60:
            tl.append(("pause", prev, a, f"turn{rec['seq']}-pause"))
        elif a > prev:
            tl.append(("other", prev, a, f"turn{rec['seq']}-gap"))
        L = listen_s.get(rec["type"], 14) * r.uniform(0.8, 1.2)
        T = (3 + 2 * rec.get("level", 1)) * r.uniform(0.6, 1.4) if rec["type"] not in ("intro", "wrap") else 2.0
        cut1, cut2 = min(b, a + L), min(b, a + L + T)
        tag = f"turn{rec['seq']}:{rec['qid']}"
        tl += [("listen", a, cut1, tag), ("think", cut1, cut2, tag), ("answer", cut2, b - 3.0 if b - 3 > cut2 else b, tag)]
        if b - 3 > cut2:
            tl.append(("other", b - 3.0, b, tag))
        prev = b
    return [x for x in tl if x[2] > x[1]]


def _events_for_phase(p, r, ph, a, b, T, nerv):
    """Hidden behaviour events (state, start, duration) inside one phase segment."""
    ev = []
    dur = b - a
    if ph == "pause":
        return ev
    if ph == "think" and r.random() < p["think_prob"]:
        s = a + r.uniform(0.3, 1.2)
        ev.append(("think", s, r.uniform(*p["think_dur"])))
    rates = [("glance", p["glance_rate"][ph] if ph in p["glance_rate"] else 0.6, (0.5, 1.5)),
             ("distract", p["distract_rate"], p["distract_dur"])]
    if ph == "answer":
        rates.append(("think", p["answer_aversion"], p["aversion_dur"]))
        rates.append(("read", p["read_rate"] * 2.0, (4.0, 9.0)))
    for st, rate, rng_d in rates:
        if rate <= 0:
            continue
        mx = rate * (1 + p["fade"]) if st == "distract" else rate
        t = a
        while True:
            t += r.expovariate(mx / 60.0)
            if t >= b:
                break
            if st == "distract" and r.random() > (1 + p["fade"] * (t / T)) / (1 + p["fade"]):
                continue
            kind = "away" if st == "distract" and r.random() < p["away_share"] else st
            ev.append((kind, t, r.uniform(*rng_d)))
    return ev


def simulate_session(pid, seed=0, minutes=12.0, timeline=None, params=None):
    """Frame-level features at 10 Hz plus the hidden truth. Returns {"frames": columns, "truth": ...}."""
    p = params or profile_params(pid, seed)
    r = _rng(f"sim|{pid}|{seed}")
    fps = DETECT["fps"]
    tl = timeline or synthetic_timeline(minutes, seed)
    T = tl[-1][2]
    n = int(T * fps)
    phase = ["other"] * n
    for ph, a, b, _ in tl:
        for i in range(int(a * fps), min(n, int(b * fps))):
            phase[i] = ph
    state = ["on"] * n
    truth_eps = []
    for ph, a, b, _ in tl:
        if ph == "pause":
            for i in range(int(a * fps), min(n, int(b * fps))):
                state[i] = "pause"
            continue
        for st, s, d in sorted(_events_for_phase(p, r, ph, a, b, T, 1.0), key=lambda e: e[1]):
            i0, i1 = int(s * fps), min(n, int((s + d) * fps))
            if i1 <= i0 or any(state[i] != "on" for i in range(i0, i1)):
                continue
            for i in range(i0, i1):
                state[i] = st
            if st in OFF_TASK:
                truth_eps.append({"state": st, "start": round(s, 2), "end": round(i1 / fps, 2)})
    # per-frame features
    cols = {k: [0.0] * n for k in ("t", "face", "conf", "yaw", "pitch", "roll", "gx", "gy", "ear", "hand",
                                    "expr", "vad", "lum")}
    bx, by = p["bias"]
    tgt = (0.0, 0.0)
    next_fix = 0
    off_dir = (0.0, 0.0)
    prev_state = None
    jit_y = jit_p = 0.0
    blink_left = touch_left = nod_left = 0
    read_x0 = read_k = 0
    for i in range(n):
        t = i / fps
        ph, st = phase[i], state[i]
        third = 0 if t < T / 3 else (1 if t < 2 * T / 3 else 2)
        nerv = p["nervous_first_third"] if third == 0 else (1 + (p["nervous_first_third"] - 1) * 0.25 if third == 1 else 1.0)
        cols["t"][i] = round(t, 2)
        cols["lum"][i] = _clip(p["lum"] + r.gauss(0, 0.03))
        if st == "pause":
            cols["face"][i] = 0
            continue
        if st != prev_state:
            ang = r.choice((-1, 1))
            if st == "think":
                off_dir = (ang * r.uniform(18, 28), r.uniform(8, 18) if r.random() < 0.7 else -r.uniform(10, 16))
            elif st == "glance":
                off_dir = (ang * r.uniform(19, 27), r.uniform(-14, 14))
            elif st == "distract":
                off_dir = (ang * r.uniform(32, 60), r.uniform(-25, 10)) if r.random() < 0.7 else (r.uniform(-10, 10), -35.0)
            elif st == "read":
                read_x0, read_k = 24.0, 0
            prev_state = st
        jit_s = p["fidget"] * min(nerv, 3.0) * 0.35
        jit_y = 0.7 * jit_y + r.gauss(0, jit_s)
        jit_p = 0.7 * jit_p + r.gauss(0, jit_s)
        if st == "away":
            cols["face"][i] = 0
            continue
        if st == "on":
            if i >= next_fix:
                sx, sy = p["on_spread"]
                tgt = (r.uniform(-sx, sx), r.uniform(-sy, sy))
                next_fix = i + r.randint(3, 12)
            ex, ey = tgt
            hy, hp = 0.25 * ex, 0.2 * ey
        elif st == "read":
            read_k += 1
            ex, ey = read_x0 + (read_k % 9) * 1.2, -4.0 - (read_k // 9 % 4) * 1.0
            hy, hp = 8.0, -2.0
        elif st == "distract":
            ex, ey = off_dir
            hy, hp = 0.8 * ex, 0.6 * ey
        else:
            ex, ey = off_dir
            hy, hp = 0.3 * ex, 0.25 * ey
        if nod_left > 0:
            hp += 5.0 * math.sin(2 * math.pi * 1.2 * (17 - nod_left) / fps)
            nod_left -= 1
        elif ph == "listen" and st == "on" and r.random() < p["nod_rate"] / 60.0 / fps * 2.0:
            nod_left = 17
        noise = p["noise"] + 0.5 * (p["fidget"] * nerv - 1) * (nerv > 1)
        conf = _clip(r.gauss(p["conf"], 0.06))
        if touch_left > 0:
            touch_left -= 1
            cols["hand"][i] = 1
            conf *= 0.75
            noise *= 1.6
        elif r.random() < p["touch_rate"] * nerv / 60.0 / fps:
            touch_left = r.randint(10, 40)
        if r.random() < p["dropout"]:
            conf = r.uniform(0.05, 0.45)
            noise *= 4
        cols["face"][i] = 1
        cols["conf"][i] = round(conf, 3)
        cols["yaw"][i] = round(hy + bx * 0.4 + jit_y + r.gauss(0, 0.6), 2)
        cols["pitch"][i] = round(hp + by * 0.4 + jit_p + r.gauss(0, 0.6), 2)
        cols["roll"][i] = round(r.gauss(0, 1.5), 2)
        cols["gx"][i] = round(ex + bx + 0.3 * jit_y + r.gauss(0, noise), 2)
        cols["gy"][i] = round(ey + by + 0.3 * jit_p + r.gauss(0, noise), 2)
        brate = DETECT["blink_norm"].get(ph, 20.0) * p["blink_mult"] * (1 + (nerv - 1) * 0.5)
        if blink_left > 0:
            blink_left -= 1
            cols["ear"][i] = round(p["ear"] * r.uniform(0.25, 0.45), 3)
        else:
            cols["ear"][i] = round(p["ear"] + r.gauss(0, 0.012), 3)
            if r.random() < brate / 60.0 / fps:
                blink_left = r.randint(1, 2)
        speaking = ph == "answer" and st in ("on", "think", "glance", "read") and r.random() > 0.12
        cols["vad"][i] = 1 if speaking else 0
        fade = 1 - p["expr_fade"] * (t / T)
        cols["expr"][i] = round(_clip(p["expr"] * fade + (0.15 if speaking else 0) + r.gauss(0, 0.06)), 3)
    observed = [s for s in state if s != "pause"]
    true_on = sum(1 for s in observed if s not in OFF_TASK) / max(1, len(observed))
    truth = {"profile": pid, "seed": seed, "minutes": round(T / 60, 2), "on_task_ratio": round(true_on, 4),
             "distraction_episodes": [e for e in truth_eps if e["end"] - e["start"] >= 2.0],
             "read_episodes": [e for e in truth_eps if e["state"] == "read"],
             "state_share": {s: round(observed.count(s) / max(1, len(observed)), 4) for s in STATES}}
    obs_min = len(observed) / fps / 60
    truth["distractions_per_10min"] = round(10 * len(truth["distraction_episodes"]) / max(obs_min, 1e-9), 3)
    return {"frames": cols, "phase": phase, "truth": truth, "timeline": tl, "params": {k: p[k] for k in
            ("distract_rate", "think_prob", "noise", "dropout", "bias", "fade")}}


# ---------------------------------------------------------------------------
# 4) Behavioral analysis framework: quality -> calibration -> events -> indicators -> scores
# ---------------------------------------------------------------------------
def _runs(flags, merge=0, min_len=1):
    """Runs of True as (start, end) frame indices, merging gaps <= merge frames."""
    out, i, n = [], 0, len(flags)
    while i < n:
        if flags[i]:
            j = i
            while j < n and flags[j]:
                j += 1
            if out and i - out[-1][1] <= merge:
                out[-1] = (out[-1][0], j)
            else:
                out.append((i, j))
            i = j
        else:
            i += 1
    return [(a, b) for a, b in out if b - a >= min_len]


def _median3(xs):
    n = len(xs)
    return [xs[i] if i in (0, n - 1) else sorted(xs[i - 1:i + 2])[1] for i in range(n)]


class BehaviorAnalyzer:
    """Turns per-frame features into events, indicators, 0-100 scores and insights."""

    def __init__(self, accommodations=()):
        self.acc = set(accommodations)

    # -- layer 1: quality gate ---------------------------------------------------
    def quality(self, F, phase):
        n = len(F["t"])
        valid, absent, unknown = [False] * n, [False] * n, [False] * n
        for i in range(n):
            if phase[i] == "pause":
                continue
            if F["lum"][i] < DETECT["min_lum"]:
                unknown[i] = True
            elif not F["face"][i]:
                absent[i] = True
            elif F["conf"][i] >= DETECT["min_conf"]:
                valid[i] = True
            else:
                unknown[i] = True
        return valid, absent, unknown

    # -- layer 2: personal calibration -------------------------------------------
    def calibrate(self, F, phase, valid):
        fps = DETECT["fps"]
        lim = int(DETECT["calibration_s"] * fps)
        idx = [i for i in range(min(lim, len(valid))) if valid[i] and phase[i] == "listen"]
        if len(idx) < 100:
            idx = [i for i in range(min(lim * 2, len(valid))) if valid[i]]
        gx, gy = [F["gx"][i] for i in idx], [F["gy"][i] for i in idx]
        cx, cy = _median(gx), _median(gy)
        sx, sy = _mad(gx), _mad(gy)
        cone = [min(DETECT["cone_max"][0], max(DETECT["cone_deg"][0], DETECT["cone_sd_mult"] * sx)),
                min(DETECT["cone_max"][1], max(DETECT["cone_deg"][1], DETECT["cone_sd_mult"] * sy))]
        ears = [F["ear"][i] for i in idx]
        ans = [F["expr"][i] for i in range(min(lim, len(valid))) if valid[i] and phase[i] == "answer"]
        base = {"cx": cx, "cy": cy, "sx": sx, "sy": sy, "cone": cone, "yaw0": _median([F["yaw"][i] for i in idx]),
                "pitch0": _median([F["pitch"][i] for i in idx]), "ear_open": _median(ears, 0.3),
                "expr0": _median(ans, None) if len(ans) > 50 else None, "frames": len(idx)}
        disp = self._fixation_dispersion(F, [i for i in idx], base)
        base["disp0"], base["disp0_sd"] = disp
        return base

    def _fixation_dispersion(self, F, idx, base):
        """Median within-fixation SD (deg) by I-VT on consecutive valid frames; and its spread."""
        fps, thr = DETECT["fps"], DETECT["ivt_deg_s"]
        sds, cur = [], []
        prev = None
        for i in idx:
            if prev is not None and i == prev + 1:
                v = math.hypot(F["gx"][i] - F["gx"][prev], F["gy"][i] - F["gy"][prev]) * fps
                if v < thr:
                    cur.append(i)
                else:
                    if len(cur) >= 3:
                        sds.append(statistics.pstdev([F["gx"][k] for k in cur]) + statistics.pstdev([F["gy"][k] for k in cur]))
                    cur = [i]
            else:
                if len(cur) >= 3:
                    sds.append(statistics.pstdev([F["gx"][k] for k in cur]) + statistics.pstdev([F["gy"][k] for k in cur]))
                cur = [i]
            prev = i
        if len(sds) < 5:
            return None, None
        return statistics.median(sds), max(_mad(sds), 0.15)

    # -- layer 3: events --------------------------------------------------------
    def events(self, F, phase, valid, absent, base):
        fps, n = DETECT["fps"], len(F["t"])
        off = [False] * n
        head = [False] * n
        hx, hy = base["cone"]
        for i in range(n):
            if absent[i]:
                off[i] = True
            elif valid[i]:
                off[i] = abs(F["gx"][i] - base["cx"]) > hx or abs(F["gy"][i] - base["cy"]) > hy
                head[i] = abs(F["yaw"][i] - base["yaw0"]) > DETECT["head_turn_deg"] or \
                    abs(F["pitch"][i] - base["pitch0"]) > DETECT["head_turn_deg"]
        # unknown frames inside an off run keep the run going (bridged by the merge gap)
        off = _median3(off)
        merge = int(DETECT["merge_gap_s"] * fps)
        eps = []
        for a, b in _runs(off, merge=merge, min_len=int(DETECT["episode_min_s"] * fps)):
            seg = range(a, b)
            ph_counts = {}
            for i in seg:
                ph_counts[phase[i]] = ph_counts.get(phase[i], 0) + 1
            ph = phase[a]                      # a look-away belongs to the phase it started in
            if ph == "pause" or max(ph_counts, key=lambda k: (ph_counts[k], k)) == "pause":
                continue
            n_abs = sum(absent[i] for i in seg)
            n_head = sum(head[i] for i in seg)
            kind = "away" if n_abs > 0.5 * (b - a) else ("head_turn" if n_head > 0.5 * (b - a) else "gaze")
            dur = (b - a) / fps
            thr = DETECT["hard_distraction_s"] if kind != "gaze" else DETECT["distraction_s"].get(ph, 2.0)
            vx = [F["gx"][i] - base["cx"] for i in seg if valid[i]]
            vy = [F["gy"][i] - base["cy"] for i in seg if valid[i]]
            eps.append({"start": round(a / fps, 2), "end": round(b / fps, 2), "dur": round(dur, 2), "phase": ph,
                        "kind": kind, "distraction": dur >= thr, "where": [_r(_median(vx), 1), _r(_median(vy), 1)],
                        "sweeps": self._sweeps(F, list(seg), valid) if kind == "gaze" else 0})
        blinks, ear_thr = [], base["ear_open"] * DETECT["blink_ear_ratio"]
        closed = [valid[i] and F["ear"][i] < ear_thr for i in range(n)]
        for a, b in _runs(closed):
            if b - a <= DETECT["blink_max_frames"]:
                blinks.append((a, phase[a]))
        touches = [(a, b) for a, b in _runs([bool(F["hand"][i]) and not absent[i] for i in range(n)], merge=2,
                                            min_len=int(DETECT["touch_min_s"] * fps))]
        nods = self._nods(F, phase, valid)
        return {"off": off, "episodes": eps, "blinks": blinks, "touches": touches, "nods": nods}

    def _sweeps(self, F, seg, valid):
        """Reading-like return sweeps: x rises >= 5 deg over the 8 frames before a drop >= 6 deg."""
        xs = _median3([F["gx"][i] for i in seg if valid[i]])
        k, drop = 0, DETECT["reading"]["sweep_drop_deg"]
        i = 8
        while i < len(xs):
            if xs[i] - xs[i - 1] <= -drop and xs[i - 1] - xs[i - 8] >= 5:
                k += 1
                i += 6
            i += 1
        return k

    def _nods(self, F, phase, valid):
        """Nod = pitch down-up cycle (>= 3 deg peak-to-peak within 1 s) while listening and facing the screen."""
        fps, n, amp = DETECT["fps"], len(F["t"]), DETECT["nod_amp_deg"]
        out, i = [], 0
        while i < n - 10:
            if phase[i] == "listen" and all(valid[i:i + 10]):
                w = F["pitch"][i:i + 10]
                lo, hi = min(w), max(w)
                if hi - lo >= 2 * amp and abs(w.index(hi) - w.index(lo)) >= 2:
                    out.append(i)
                    i += int(1.5 * fps)
                    continue
            i += 1
        return out

    # -- layer 4: indicators ------------------------------------------------------
    def indicators(self, F, phase, valid, absent, unknown, base, ev, span=None):
        fps = DETECT["fps"]
        n = len(F["t"])
        a, b = span or (0, n)
        obs = [i for i in range(a, b) if (valid[i] or absent[i])]
        n_obs = len(obs)
        mins = n_obs / fps / 60
        eps = [e for e in ev["episodes"] if a / fps <= e["start"] < b / fps]
        dist = [e for e in eps if e["distraction"]]
        dist_frames = sum(int(round(e["dur"] * fps)) for e in dist)
        listen = [i for i in obs if phase[i] == "listen"]
        listen_valid = [i for i in listen if valid[i]]
        on_listen = sum(1 for i in listen if not ev["off"][i])
        ph_min = {}
        for i in obs:
            if valid[i]:
                ph_min[phase[i]] = ph_min.get(phase[i], 0) + 1 / fps / 60
        bl = [ph for k, ph in ev["blinks"] if a <= k < b]
        exp_blinks = sum(DETECT["blink_norm"].get(ph, 20.0) * m for ph, m in ph_min.items())
        touches = [t for t in ev["touches"] if a <= t[0] < b]
        nods = [k for k in ev["nods"] if a <= k < b]
        speeds = []
        for i in range(max(a, 1), b):
            if valid[i] and valid[i - 1] and not ev["off"][i]:
                speeds.append((abs(F["yaw"][i] - F["yaw"][i - 1]) + abs(F["pitch"][i] - F["pitch"][i - 1])) * fps)
        on_idx = [i for i in range(a, b) if valid[i] and not ev["off"][i]]
        disp, _ = self._fixation_dispersion(F, on_idx, base)
        dz = None
        if disp is not None and base.get("disp0") is not None:
            dz = max(0.0, (disp - base["disp0"]) / base["disp0_sd"])
        third = (b - a) // 3
        e_last = [F["expr"][i] for i in range(b - third, b) if valid[i] and phase[i] == "answer"]
        expr_ret = None
        if base.get("expr0") and len(e_last) > 50:
            expr_ret = _median(e_last) / base["expr0"]
        listen_min = len(listen_valid) / fps / 60
        total = b - a - sum(1 for i in range(a, b) if phase[i] == "pause")
        return {
            "observed_min": _r(mins, 2), "coverage": _r(sum(valid[a:b]) / max(1, total), 3),
            "on_task_ratio": _r(1 - dist_frames / n_obs, 4) if n_obs else None,
            "distractions": len(dist), "distraction_time_s": _r(dist_frames / fps, 1),
            "distractions_per_10min": _r(10 * len(dist) / mins, 2) if mins > 0.5 else None,
            "glances": len(eps) - len(dist), "glances_per_min": _r((len(eps) - len(dist)) / mins, 2) if mins > 0.5 else None,
            "distraction_kinds": {k: sum(1 for e in dist if e["kind"] == k) for k in ("gaze", "head_turn", "away")},
            "gaze_dispersion_deg": _r(disp, 2), "gaze_dispersion_z": _r(dz, 2),
            "face_presence": _r(1 - sum(absent[a:b]) / n_obs, 4) if n_obs else None,
            "listen_on_screen": _r(on_listen / len(listen), 4) if len(listen) > 30 else None,
            "expressivity_retention": _r(expr_ret, 3),
            "nods_per_listen_min": _r(len(nods) / listen_min, 2) if listen_min > 0.5 else None,
            "self_touch_per_min": _r(len(touches) / mins, 2) if mins > 0.5 else None,
            "blink_per_min": _r(len(bl) / sum(ph_min.values()), 1) if sum(ph_min.values()) > 0.5 else None,
            "blink_ratio": _r(len(bl) / exp_blinks, 3) if exp_blinks > 5 else None,
            "fidget_deg_s": _r(_median(speeds, None), 2) if len(speeds) > 50 else None,
            "fidget_ratio": _r(_median(speeds) / DETECT["fidget_norm_deg_s"], 3) if len(speeds) > 50 else None,
        }

    # -- layer 5: windows and quality ------------------------------------------------
    def windows(self, F, phase, valid, absent, unknown, ev):
        fps, w = DETECT["fps"], DETECT["window_s"] * DETECT["fps"]
        n = len(F["t"])
        out = []
        dist_eps = [e for e in ev["episodes"] if e["distraction"]]
        for a in range(0, n, w):
            b = min(n, a + w)
            if b - a < w // 2:
                break
            act = [i for i in range(a, b) if phase[i] != "pause"]
            if len(act) < (b - a) // 2:
                continue
            q = sum(valid[i] for i in act) / len(act)
            obs = sum(1 for i in act if valid[i] or absent[i])
            lost = 0
            for e in dist_eps:
                lo, hi = max(a / fps, e["start"]), min(b / fps, e["end"])
                if hi > lo:
                    lost += hi - lo
            on_task = 1 - lost * fps / obs if obs else None
            n_d = sum(1 for e in dist_eps if a / fps <= e["start"] < b / fps)
            score = None
            if q >= DETECT["window_min_quality"] and on_task is not None:
                score = map_value("F1", on_task) * 0.7 + (100 if n_d == 0 else (55 if n_d == 1 else 20)) * 0.3
            out.append({"t0": round(a / fps, 1), "quality": round(q, 3), "on_task": _r(on_task, 3), "distractions": n_d,
                        "focus": _r(score, 1), "phase_mix": max(set(phase[a:b]), key=phase[a:b].count)})
        return out

    # -- full analysis -------------------------------------------------------------
    def analyze(self, F, phase):
        valid, absent, unknown = self.quality(F, phase)
        base = self.calibrate(F, phase, valid)
        ev = self.events(F, phase, valid, absent, base)
        ind = self.indicators(F, phase, valid, absent, unknown, base, ev)
        win = self.windows(F, phase, valid, absent, unknown, ev)
        n = len(F["t"])
        thirds = [self.indicators(F, phase, valid, absent, unknown, base, ev, span=(k * n // 3, (k + 1) * n // 3))
                  for k in range(3)]
        sc = score_session(ind, win, self.acc)
        return {"calibration": {k: (_r(v, 2) if isinstance(v, float) else v) for k, v in base.items()},
                "indicators": ind, "windows": win, "thirds": thirds, "events": ev, "scores": sc,
                "pattern": attention_pattern(win, thirds, sc), "handoff_day49": reading_handoff(ev)}


# ---------------------------------------------------------------------------
# 5) Scoring: indicators -> sub-scores -> dimensions -> index, with confidence and abstention
# ---------------------------------------------------------------------------
ACCOMMODATION_OFF = {"tics_or_tremor": ["N3"], "low_vision_or_strabismus": ["F3", "E2"],
                     "facial_paralysis": ["E3"], "no_nodding_culture": ["E4"]}


def _dimension(codes, values, off):
    num = den = 0.0
    used = {}
    for c in codes:
        v = values.get(MAPPING[c]["indicator"])
        if c in off or v is None:
            used[c] = None
            continue
        s = map_value(c, v)
        used[c] = _r(s, 1)
        num += MAPPING[c]["weight"] * s
        den += MAPPING[c]["weight"]
    return (num / den if den else None), used, den


def score_session(ind, windows, accommodations=()):
    off = {c for a in accommodations for c in ACCOMMODATION_OFF.get(a, [])}
    ok_w = [w for w in windows if w["focus"] is not None]
    cov = ind["coverage"] or 0.0
    abstain = cov < DETECT["abstain"]["coverage"] or len(ok_w) < DETECT["abstain"]["windows"]
    dims, subs, mass = {}, {}, {}
    for d in DIMENSIONS:
        codes = [c for c in MAPPING if MAPPING[c]["dimension"] == d]
        val, used, den = _dimension(codes, ind, off)
        dims[d], mass[d] = (None if abstain or val is None else _r(val, 1)), den
        subs.update(used)
    index = None
    if not abstain and dims["focus"] is not None and dims["engagement"] is not None:
        index = round(DIMENSIONS["focus"]["in_index"] * dims["focus"] + DIMENSIONS["engagement"]["in_index"] * dims["engagement"], 1)
    conf = "none" if abstain else ("high" if cov >= 0.85 and len(ok_w) >= 20 else ("medium" if cov >= 0.7 and len(ok_w) >= 10 else "low"))
    interval = None
    if index is not None:
        # 80% interval: block bootstrap of the 30-s window focus scores, centred on the session index
        r = _rng(f"boot|{len(ok_w)}|{index}")
        fs = [w["focus"] for w in ok_w]
        mu = statistics.mean(fs)
        bs = sorted(statistics.mean(r.choice(fs) for _ in fs) for _ in range(300))
        lo, hi = bs[int(0.1 * len(bs))] - mu, bs[int(0.9 * len(bs))] - mu
        interval = [round(max(0, index + lo * 0.6), 1), round(min(100, index + hi * 0.6), 1)]
    band = None if index is None else next(lbl for cut, lbl in INDEX_BANDS if index >= cut)
    return {"abstain": abstain, "confidence": conf, "usable_windows": len(ok_w), "dimensions": dims,
            "sub_scores": subs, "switched_off": sorted(off), "index": index, "interval80": interval, "band": band,
            "decision_weight": POLICY["decision_weight"]}


def attention_pattern(windows, thirds, sc):
    if sc["abstain"]:
        return {"pattern": "insufficient signal", "thirds": None, "dips": None}
    ws = [w for w in windows if w["focus"] is not None]
    k = len(ws)
    m = [statistics.mean([w["focus"] for w in ws[i * k // 3:(i + 1) * k // 3]] or [0]) for i in range(3)]
    dips = [i for i, w in enumerate(ws) if w["focus"] < 60]
    spread = len({min(2, 3 * i // k) for i in dips})
    allm = statistics.mean(w["focus"] for w in ws)
    if allm < 55:
        p = "low throughout"
    elif m[2] <= m[0] - 15:
        p = "fading"
    elif m[2] >= m[0] + 15:
        p = "warming up"
    elif len(dips) >= max(3, k // 10) and spread >= 2:
        p = "intermittent"
    else:
        p = "steady"
    n1 = thirds[0]["self_touch_per_min"] or 0
    n3 = thirds[2]["self_touch_per_min"] or 0
    f1, f3 = thirds[0]["fidget_ratio"] or 1, thirds[2]["fidget_ratio"] or 1
    settling = (n1 >= 0.6 and n1 >= 1.8 * max(n3, 0.1)) or (f1 >= 1.35 and f1 >= 1.25 * f3)
    return {"pattern": p, "thirds": [round(x, 1) for x in m], "dips": len(dips), "nervousness_settles": settling}


def reading_handoff(ev):
    """Reading-like off-screen gaze in answers: repeated episodes at one place with return sweeps.
    Day 48 does not judge it; the evidence goes to Day 49 (integrity) for a person to review."""
    R = DETECT["reading"]
    cand = [e for e in ev["episodes"] if e["phase"] == "answer" and e["kind"] == "gaze" and e["dur"] >= R["min_episode_s"]
            and e["sweeps"] >= R["sweeps_per_episode"] and e["where"][0] is not None]
    if len(cand) < R["episodes"]:
        return {"raised": False, "episodes": len(cand)}
    xs, ys = [e["where"][0] for e in cand], [e["where"][1] for e in cand]
    mx, my = _median(xs), _median(ys)
    near = [e for e in cand if abs(e["where"][0] - mx) <= R["spread_deg"] and abs(e["where"][1] - my) <= R["spread_deg"]]
    raised = len(near) >= R["episodes"]
    return {"raised": raised, "episodes": len(near), "location_deg": [_r(mx, 1), _r(my, 1)],
            "seconds": _r(sum(e["dur"] for e in near), 1),
            "to": "Day 49 integrity review (person decides); no effect on behaviour or technical scores"}


# ---------------------------------------------------------------------------
# 6) Insights: signal patterns -> plain-language statements with evidence
# ---------------------------------------------------------------------------
INSIGHT_RULES = [
    ("I0", "abstain", "Video quality was too low for a behaviour summary (lighting or camera); nothing is inferred.",
     "not a sign of anything about the candidate"),
    ("I1", "focus >= 75 and pattern steady", "Attention stayed on the interview for most of the session.",
     "not a measure of interest or ability"),
    ("I2", "glances or thinking look-aways frequent, few distractions",
     "Often looks away briefly while thinking or speaking and returns - a normal thinking pattern, not counted as distraction.",
     "not avoidance or dishonesty"),
    ("I3", "pattern fading", "Attention dropped in the last part of the session; consider session length or a break.",
     "not lack of motivation"),
    ("I4", "pattern intermittent or distractions >= 3/10 min",
     "Repeated look-aways or leaving the frame; the environment may have been distracting.",
     "not a judgement; check the environment with the candidate"),
    ("I5", "nervousness settles", "Some visible nervous gestures early on that eased as the interview went on.",
     "nervousness is normal and is never scored"),
    ("I6", "nods while listening", "Nods while listening (back-channel responses).", "absence means nothing"),
    ("I7", "confidence low", "Behaviour summary has low confidence (partial video); read with care.", ""),
    ("I8", "reading-like gaze", "Reading-like off-screen gaze in several answers was sent to the Day 49 "
                                "integrity review; Day 48 does not judge it.", "not an accusation"),
    ("I9", "pattern warming up", "Attention rose after the opening minutes.", ""),
]


def insights(sc, ind, pattern, handoff):
    out = []

    def add(rid, evidence):
        r = next(x for x in INSIGHT_RULES if x[0] == rid)
        out.append({"id": rid, "insight": r[2], "evidence": evidence, "is_not": r[3]})

    if sc["abstain"]:
        add("I0", f"coverage {ind['coverage']}, usable windows {sc['usable_windows']}")
        return out
    f = sc["dimensions"]["focus"]
    if f is not None and f >= 75 and pattern["pattern"] == "steady":
        add("I1", f"focus {f}, on-task {round(100 * ind['on_task_ratio'])}%, {ind['distractions']} distraction(s)")
    if (ind["glances_per_min"] or 0) >= 1.5 and (ind["distractions_per_10min"] or 0) < 3:
        add("I2", f"{ind['glances']} short look-aways ({ind['glances_per_min']}/min) below the phase thresholds")
    if pattern["pattern"] == "fading":
        add("I3", f"window focus by thirds {pattern['thirds']}")
    if pattern["pattern"] == "warming up":
        add("I9", f"window focus by thirds {pattern['thirds']}")
    if pattern["pattern"] in ("intermittent", "low throughout") or (ind["distractions_per_10min"] or 0) >= 3:
        k = ind["distraction_kinds"]
        add("I4", f"{ind['distractions']} distractions ({ind['distractions_per_10min']}/10 min, {ind['distraction_time_s']} s): "
                  f"gaze {k['gaze']}, head turn {k['head_turn']}, out of frame {k['away']}")
    if pattern.get("nervousness_settles"):
        add("I5", "self-touch / fidget higher in the first third than the last")
    if (ind["nods_per_listen_min"] or 0) >= 0.5:
        add("I6", f"{ind['nods_per_listen_min']} nods per listening minute")
    if sc["confidence"] == "low":
        add("I7", f"coverage {ind['coverage']}, usable windows {sc['usable_windows']}")
    if handoff.get("raised"):
        add("I8", f"{handoff['episodes']} episodes, {handoff['seconds']} s at {handoff['location_deg']} deg")
    return out


# ---------------------------------------------------------------------------
# 7) Report format, per-question notes and Day 46 / Day 49 hooks
# ---------------------------------------------------------------------------
_S100 = {"type": ["number", "null"], "minimum": 0, "maximum": 100}
BEHAVIOR_REPORT_SCHEMA = {
    "type": "object",
    "required": ["report_id", "schema", "model_version", "candidate", "summary", "dimensions", "indicators",
                 "pattern", "insights", "per_question", "handoff_day49", "quality", "policy", "audit"],
    "properties": {
        "report_id": {"type": "string"}, "schema": {"type": "string", "enum": [SCHEMA_ID]},
        "model_version": {"type": "string"},
        "candidate": {"type": "object", "required": ["id", "source", "minutes", "consent"],
                      "properties": {"id": {"type": "string"}, "source": {"type": "string"},
                                     "minutes": {"type": "number"}, "consent": {"type": "boolean"}}},
        "summary": {"type": "object", "required": ["index", "band", "confidence", "headline", "decision_weight"],
                    "properties": {"index": _S100, "band": {"type": ["string", "null"],
                                                            "enum": [b for _, b in INDEX_BANDS] + [None]},
                                   "confidence": {"type": "string", "enum": ["high", "medium", "low", "none"]},
                                   "interval80": {"type": ["array", "null"]}, "headline": {"type": "string"},
                                   "decision_weight": {"type": "number", "enum": [0.0, 0]}}},
        "dimensions": {"type": "object", "required": list(DIMENSIONS),
                       "properties": {d: {"type": "object", "required": ["score", "sub_scores"],
                                          "properties": {"score": _S100}} for d in DIMENSIONS}},
        "indicators": {"type": "object", "required": ["focus_level", "distraction_frequency", "nervous_gestures"]},
        "pattern": {"type": "object", "required": ["pattern"],
                    "properties": {"pattern": {"type": "string", "enum": ["steady", "fading", "warming up", "intermittent",
                                                                          "low throughout", "insufficient signal"]}}},
        "insights": {"type": "array", "items": {"type": "object", "required": ["id", "insight", "evidence"]}},
        "per_question": {"type": "array", "items": {"type": "object", "required": ["turn", "qid", "notes"]}},
        "handoff_day49": {"type": "object", "required": ["raised"]},
        "quality": {"type": "object", "required": ["coverage", "usable_windows", "calibration"]},
        "policy": {"type": "object", "required": ["decision_weight", "never"]},
        "audit": {"type": "object", "required": ["mapping_sha", "frames"]},
    },
}


def _mapping_sha():
    blob = json.dumps({"m": MAPPING, "d": DETECT, "dim": DIMENSIONS}, sort_keys=True, default=str)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def per_question_notes(res_beh, timeline):
    """Notes per interview turn from the events inside it (the Day 46 behavior_note payloads)."""
    ev = res_beh["events"]
    fps = DETECT["fps"]
    turns = {}
    for ph, a, b, tag in timeline:
        if ph == "pause":
            continue
        key = tag[:-4] if tag.endswith("-gap") else tag
        lo, hi = turns.get(key, (a, b))
        turns[key] = (min(lo, a), max(hi, b))
    out = []
    for key, (a, b) in sorted(turns.items(), key=lambda kv: kv[1][0]):
        d = [e for e in ev["episodes"] if e["distraction"] and a <= e["start"] < b]
        t = [x for x in ev["touches"] if a <= x[0] / fps < b]
        rd = [e for e in ev["episodes"] if a <= e["start"] < b and e["phase"] == "answer" and e["sweeps"] >= 2
              and e["dur"] >= DETECT["reading"]["min_episode_s"]]
        notes = []
        if d:
            kinds = sorted({e["kind"] for e in d})
            notes.append(f"{len(d)} distraction(s), {round(sum(e['dur'] for e in d), 1)} s ({', '.join(kinds)}) "
                         f"in {', '.join(sorted({e['phase'] for e in d}))}")
        if len(t) >= 3:
            notes.append(f"{len(t)} self-touch gestures")
        if rd and res_beh["handoff_day49"].get("raised"):
            notes.append("reading-like off-screen gaze (Day 49 review)")
        if notes:
            q = key.split(":")[1] if ":" in key else key
            turn = int(key[4:].split(":")[0]) if key.startswith("turn") and ":" in key else None
            out.append({"turn": turn, "qid": q, "start_s": round(a, 1), "notes": notes, "event": "behavior_note"})
    return out


def build_behavior_report(res_beh, cid, source, timeline, consent=True):
    ind, sc, pat = res_beh["indicators"], res_beh["scores"], res_beh["pattern"]
    ins = insights(sc, ind, pat, res_beh["handoff_day49"])
    if sc["abstain"]:
        head = "No behaviour summary: the video could not support one (quality gate)."
    else:
        head = (f"{sc['band']} (index {sc['index']}, {sc['confidence']} confidence): focus {sc['dimensions']['focus']}, "
                f"engagement {sc['dimensions']['engagement']}; {ind['distractions']} distraction(s) "
                f"({ind['distractions_per_10min']}/10 min); attention {pat['pattern']}.")
    dims = {d: {"score": sc["dimensions"][d], "name": DIMENSIONS[d]["name"], "in_index": DIMENSIONS[d]["in_index"],
                "sub_scores": {c: sc["sub_scores"][c] for c in MAPPING if MAPPING[c]["dimension"] == d}} for d in DIMENSIONS}
    th = res_beh["thirds"]
    rep = {
        "report_id": f"BEH-{cid}-{hashlib.sha256(json.dumps(ind, sort_keys=True).encode()).hexdigest()[:8]}",
        "schema": SCHEMA_ID, "model_version": MODEL_VERSION,
        "candidate": {"id": cid, "source": source, "minutes": round(timeline[-1][2] / 60, 1), "consent": consent},
        "summary": {"index": sc["index"], "band": sc["band"], "confidence": sc["confidence"],
                    "interval80": sc["interval80"], "headline": head, "decision_weight": POLICY["decision_weight"]},
        "dimensions": dims,
        "indicators": {
            "focus_level": {"score": sc["dimensions"]["focus"], "on_task_ratio": ind["on_task_ratio"],
                            "gaze_dispersion_z": ind["gaze_dispersion_z"], "by_third": pat["thirds"]},
            "distraction_frequency": {"per_10min": ind["distractions_per_10min"], "count": ind["distractions"],
                                      "seconds": ind["distraction_time_s"], "kinds": ind["distraction_kinds"],
                                      "glances_not_counted": ind["glances"],
                                      "by_third": [x["distractions_per_10min"] for x in th]},
            "nervous_gestures": {"self_touch_per_min": ind["self_touch_per_min"], "blink_per_min": ind["blink_per_min"],
                                 "blink_ratio": ind["blink_ratio"], "fidget_ratio": ind["fidget_ratio"],
                                 "self_touch_by_third": [x["self_touch_per_min"] for x in th],
                                 "note": "context only; never scored against the candidate"},
            "engagement": {"face_presence": ind["face_presence"], "listen_on_screen": ind["listen_on_screen"],
                           "expressivity_retention": ind["expressivity_retention"],
                           "nods_per_listen_min": ind["nods_per_listen_min"]},
        },
        "pattern": pat, "insights": ins, "per_question": per_question_notes(res_beh, timeline),
        "handoff_day49": res_beh["handoff_day49"],
        "quality": {"coverage": ind["coverage"], "usable_windows": sc["usable_windows"],
                    "calibration": {k: res_beh["calibration"][k] for k in ("cx", "cy", "cone", "frames")}},
        "policy": {"decision_weight": POLICY["decision_weight"], "never": POLICY["never"],
                   "switched_off": sc["switched_off"]},
        "audit": {"mapping_sha": _mapping_sha(), "frames": len(res_beh["events"]["off"]), "version": VERSION},
    }
    return rep


def render_text(rep):
    s, i = rep["summary"], rep["indicators"]
    L = [f"BEHAVIOUR SUMMARY  {rep['candidate']['id']}  ({rep['candidate']['minutes']} min, {rep['candidate']['source']})",
         f"  {s['headline']}"]
    if s["index"] is not None:
        L.append(f"  index {s['index']} (80% {s['interval80'][0]}-{s['interval80'][1]})  decision weight {s['decision_weight']}")
        for d, v in rep["dimensions"].items():
            subs = "  ".join(f"{c} {x}" for c, x in v["sub_scores"].items() if x is not None)
            L.append(f"  {v['name']:<11}{'-' if v['score'] is None else v['score']:>6}   {subs}")
        L.append(f"  distraction frequency {i['distraction_frequency']['per_10min']}/10 min "
                 f"(by third {i['distraction_frequency']['by_third']}); glances not counted "
                 f"{i['distraction_frequency']['glances_not_counted']}")
        L.append(f"  nervous gestures (context): touch {i['nervous_gestures']['self_touch_per_min']}/min, "
                 f"blink x{i['nervous_gestures']['blink_ratio']}, fidget x{i['nervous_gestures']['fidget_ratio']}")
    for x in rep["insights"]:
        L.append(f"  - {x['insight']} [{x['evidence']}]")
    for q in rep["per_question"][:6]:
        L.append(f"  turn {q['turn']} {q['qid']}: {'; '.join(q['notes'])}")
    if len(rep["per_question"]) > 6:
        L.append(f"  ... {len(rep['per_question']) - 6} more question notes")
    return "\n".join(L)


def analyze_simulated(pid, seed=0, minutes=12.0, accommodations=(), timeline=None, cid=None):
    sim = simulate_session(pid, seed, minutes, timeline=timeline)
    beh = BehaviorAnalyzer(accommodations).analyze(sim["frames"], sim["phase"])
    rep = build_behavior_report(beh, cid or f"{pid}-s{seed}", f"simulated profile {pid} ({PROFILES[pid][0]})",
                                sim["timeline"])
    return sim, beh, rep


# ---------------------------------------------------------------------------
# 8) Day 46 / Day 47 integration: behaviour runs beside the technical interview, never inside it
# ---------------------------------------------------------------------------
DEMO_BEHAVIOR = {"T01": "P01", "T02": "P04", "T03": "P02", "T04": "P07", "T05": "P05"}


class BehaviorHookCandidate(d47.TextSimCandidate):
    """Day 47 text candidate that also raises the Day 46 'behavior' event on turns with a behaviour note.
    The underlying listen result is held back one call, so answers and the RNG stream do not change."""

    def __init__(self, *a, notes=None, **kw):
        super().__init__(*a, **kw)
        self.notes, self.raised, self.held = dict(notes or {}), [], None

    def listen(self, item, turn_no, attempt):
        if self.held is not None:
            ev, self.held = self.held, None
            return ev
        if attempt == 0 and turn_no in self.notes:
            self.held = super().listen(item, turn_no, attempt)
            self.raised.append({"turn": turn_no, "notes": self.notes.pop(turn_no)})
            return "behavior"
        return super().listen(item, turn_no, attempt)


def _demo_plan(scorer, c):
    reqs = {r[0]: r for r in d46.DEMO_REQUISITIONS}
    _, title, jd = reqs[c["requisition"]]
    rr = d46.resolve_role(title, jd, scorer.sources)
    ex = d46.effective_experience(c["resume"], rr["role"], scorer.sources)
    plan = d46.plan_interview(rr["role"], ex["relevant_years"], scorer.sources, weights=rr["weights"],
                              skills=ex["skills"], years_source="resume (Day 10 parser), role-relevant",
                              plan_id=f"{c['id']}-tech")
    return plan, ex, title


def interview_packet(scorer, cid):
    """Technical interview (Day 46/47) + behaviour analysis on its timeline + behavior_note hooks.
    Returns the packet and the isolation evidence (technical outcome with and without the hooks)."""
    c = next(x for x in d46.DEMO_CANDIDATES if x["id"] == cid)
    plan, ex, title = _demo_plan(scorer, c)
    kw = dict(styles=d47.DEMO_STYLES.get(cid), script=dict(c["script"]), p_clarify=0.0, p_silence=0.0)
    res, _ = d47.run_interview(scorer, plan, cid, c["theta"], cid, **kw)
    rep_t = d47.build_report(res, plan, cid, c["requisition"], ex["skills"])
    pid = DEMO_BEHAVIOR[cid]
    tl = timeline_from_records(res, cid)
    sim, beh, rep_b = analyze_simulated(pid, seed=c["seed"], timeline=tl, cid=cid)
    rep_b["candidate"]["source"] = f"Day 46/47 interview {plan.plan_id}, behaviour profile {pid} ({PROFILES[pid][0]})"
    notes = {q["turn"] - 1: q["notes"] for q in rep_b["per_question"] if q["turn"]}
    cand = BehaviorHookCandidate(cid, c["theta"], scorer, styles=kw["styles"], seed=cid, script=dict(c["script"]),
                                 p_clarify=0.0, p_silence=0.0, notes=notes)
    res2 = d47.ScoredSession(plan, scorer.h, cand, seed=cid).run()
    rep_t2 = d47.build_report(res2, plan, cid, c["requisition"], ex["skills"])
    fired = [x for x in res2["trace"] if x["event"] == "behavior_note"]
    keep = ("technical_score", "demonstrated_level", "band_fit", "recommendation", "confidence")
    iso = {"technical_summary_equal": {k: rep_t["summary"][k] for k in keep} == {k: rep_t2["summary"][k] for k in keep},
           "grades_equal": [r["grade"] for r in res["records"]] == [r["grade"] for r in res2["records"]],
           "behavior_note_events": len(fired), "notes_raised": len(cand.raised),
           "state_unchanged_on_note": all(x["from"] == x["to"] for x in fired),
           "terminal_state": [res["terminal_state"], res2["terminal_state"]]}
    packet = {"candidate": cid, "role": title, "technical_summary": {k: rep_t["summary"][k] for k in keep + ("headline",)},
              "behavior_report": rep_b, "combined_view": combined_view(rep_t, rep_b)}
    return packet, iso, sim, beh


def combined_view(rep_t, rep_b):
    """What the reviewer sees: the technical recommendation stays as Day 47 made it; behaviour is context."""
    s = rep_b["summary"]
    return {"recommendation": rep_t["summary"]["recommendation"], "recommendation_source": "Day 47 rules only",
            "behaviour_context": s["headline"], "behaviour_band": s["band"], "behaviour_weight": s["decision_weight"],
            "support_actions": [a for a, cond in (
                ("offer a short break in long interviews", rep_b["pattern"]["pattern"] == "fading"),
                ("open with a warm-up question and a slower pace", rep_b["pattern"].get("nervousness_settles")),
                ("check the environment with the candidate", rep_b["pattern"]["pattern"] in ("intermittent", "low throughout")),
                ("ask the candidate to adjust lighting/camera", s["confidence"] in ("low", "none"))) if cond],
            "day49": rep_b["handoff_day49"].get("raised", False)}


# ---------------------------------------------------------------------------
# 9) Validation on simulated sessions (hidden truth known)
# ---------------------------------------------------------------------------
VAL = {"seeds": 8, "minutes": 12.0}


def naive_score(sim):
    """A naive baseline used by many proctoring tools: share of frames looking inside a fixed screen cone,
    no calibration, no phase awareness, every look-away counted."""
    F, ph = sim["frames"], sim["phase"]
    n_obs = on = 0
    for i in range(len(F["t"])):
        if ph[i] == "pause":
            continue
        n_obs += 1
        if F["face"][i] and F["conf"][i] >= DETECT["min_conf"] and abs(F["gx"][i]) <= DETECT["cone_deg"][0] \
                and abs(F["gy"][i]) <= DETECT["cone_deg"][1]:
            on += 1
    return map_value("F1", on / max(1, n_obs)), on / max(1, n_obs)


def oracle_focus(truth):
    """The score the mapping would give with perfect detection (the target for the detectors)."""
    return 0.5 * map_value("F1", truth["on_task_ratio"]) + 0.3 * map_value("F2", truth["distractions_per_10min"]) + 0.2 * 100


def _match(det, tru):
    """Episode matching: overlap >= 50% of the shorter episode."""
    used, tp = set(), 0
    for d in det:
        for k, t in enumerate(tru):
            if k in used:
                continue
            ov = min(d["end"], t["end"]) - max(d["start"], t["start"])
            if ov > 0 and ov >= 0.5 * min(d["end"] - d["start"], t["end"] - t["start"]):
                used.add(k)
                tp += 1
                break
    return tp


def _ranks(xs):
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    r = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        for k in range(i, j + 1):
            r[order[k]] = (i + j) / 2
        i = j + 1
    return r


def pearson(xs, ys):
    mx, my = statistics.mean(xs), statistics.mean(ys)
    sx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    sy = math.sqrt(sum((y - my) ** 2 for y in ys))
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / (sx * sy) if sx and sy else 0.0


def spearman(xs, ys):
    return pearson(_ranks(xs), _ranks(ys))


def run_population(seeds=None, minutes=None):
    seeds, minutes = seeds or VAL["seeds"], minutes or VAL["minutes"]
    rows = []
    for pid in PROFILES:
        for s in range(seeds):
            sim, beh, rep = analyze_simulated(pid, s, minutes)
            t, ind, sc = sim["truth"], beh["indicators"], beh["scores"]
            det = [e for e in beh["events"]["episodes"] if e["distraction"]]
            tp = _match(det, t["distraction_episodes"])
            nv, nv_ratio = naive_score(sim)
            obs_min = ind["observed_min"] or 1
            rows.append({"profile": pid, "seed": s, "true_on_task": t["on_task_ratio"],
                         "true_dist_10": t["distractions_per_10min"], "oracle_focus": _r(oracle_focus(t), 1),
                         "focus": sc["dimensions"]["focus"], "index": sc["index"], "engagement": sc["dimensions"]["engagement"],
                         "composure": sc["dimensions"]["composure"], "abstain": sc["abstain"], "confidence": sc["confidence"],
                         "on_task": ind["on_task_ratio"], "dist_10": ind["distractions_per_10min"],
                         "naive_focus": _r(nv, 1), "naive_on_screen": _r(nv_ratio, 3),
                         "det": len(det), "truth_eps": len(t["distraction_episodes"]), "tp": tp,
                         "false_per_10": _r(10 * (len(det) - tp) / obs_min, 2),
                         "handoff": rep["handoff_day49"]["raised"], "pattern": beh["pattern"]["pattern"],
                         "settles": beh["pattern"].get("nervousness_settles"), "interval": sc["interval80"],
                         "touch_first": beh["thirds"][0]["self_touch_per_min"], "touch_last": beh["thirds"][2]["self_touch_per_min"]})
    return rows


def summarize(rows):
    scored = [r for r in rows if not r["abstain"]]
    tp, det, tru = sum(r["tp"] for r in scored), sum(r["det"] for r in scored), sum(r["truth_eps"] for r in scored)
    by = {}
    for pid in PROFILES:
        rs = [r for r in rows if r["profile"] == pid]
        sr = [r for r in rs if not r["abstain"]]
        by[pid] = {"name": PROFILES[pid][0], "n": len(rs), "abstain_pct": round(100 * (len(rs) - len(sr)) / len(rs)),
                   "true_on_task": round(statistics.mean(r["true_on_task"] for r in rs), 3),
                   "oracle_focus": round(statistics.mean(r["oracle_focus"] for r in rs), 1),
                   "focus": round(statistics.mean(r["focus"] for r in sr), 1) if sr else None,
                   "naive_focus": round(statistics.mean(r["naive_focus"] for r in rs), 1),
                   "focus_error": round(statistics.mean(r["focus"] - r["oracle_focus"] for r in sr), 1) if sr else None,
                   "naive_error": round(statistics.mean(r["naive_focus"] - r["oracle_focus"] for r in rs), 1),
                   "index": round(statistics.mean(r["index"] for r in sr), 1) if sr else None,
                   "composure": round(statistics.mean(r["composure"] for r in sr), 1) if sr else None,
                   "false_per_10": round(statistics.mean(r["false_per_10"] for r in sr), 2) if sr else None,
                   "handoff_pct": round(100 * sum(r["handoff"] for r in rs) / len(rs)),
                   "settles_pct": round(100 * sum(bool(r["settles"]) for r in sr) / len(sr)) if sr else None,
                   "patterns": {p: sum(1 for r in sr if r["pattern"] == p) for p in sorted({r["pattern"] for r in sr})}}
    fx = [r["focus"] for r in scored]
    tx = [r["true_on_task"] for r in scored]
    nx = [r["naive_focus"] for r in scored]
    cover = [r for r in scored if r["interval"]]
    return {"sessions": len(rows), "scored": len(scored),
            "episode_precision_pct": round(100 * tp / max(1, det), 1), "episode_recall_pct": round(100 * tp / max(1, tru), 1),
            "spearman_focus_truth": round(spearman(fx, tx), 3), "spearman_naive_truth": round(spearman(nx, tx), 3),
            "mae_focus_oracle": round(statistics.mean(abs(r["focus"] - r["oracle_focus"]) for r in scored), 2),
            "mae_naive_oracle": round(statistics.mean(abs(r["naive_focus"] - r["oracle_focus"]) for r in scored), 2),
            "on_task_mae": round(statistics.mean(abs(r["on_task"] - r["true_on_task"]) for r in scored), 4),
            "by_profile": by, "intervals": len(cover)}


def camera_offset_check(seeds=4):
    """Same behaviour (P01), camera at the screen vs 14 deg to the side: the score must not move."""
    out = []
    for s in range(seeds):
        p0 = profile_params("P01", s)
        p1 = dict(p0, bias=(14.0, -4.0))
        a = simulate_session("P01", s, VAL["minutes"], params=p0)
        b = simulate_session("P01", s, VAL["minutes"], params=p1)
        fa = BehaviorAnalyzer().analyze(a["frames"], a["phase"])["scores"]["dimensions"]["focus"]
        fb = BehaviorAnalyzer().analyze(b["frames"], b["phase"])["scores"]["dimensions"]["focus"]
        out.append({"seed": s, "focus_centered": fa, "focus_offset": fb, "naive_centered": _r(naive_score(a)[0], 1),
                    "naive_offset": _r(naive_score(b)[0], 1)})
    return out


def accommodation_check():
    sim = simulate_session("P04", 1, VAL["minutes"])
    a = BehaviorAnalyzer().analyze(sim["frames"], sim["phase"])["scores"]
    b = BehaviorAnalyzer(["tics_or_tremor"]).analyze(sim["frames"], sim["phase"])["scores"]
    return {"composure_default": a["dimensions"]["composure"], "composure_tics_declared": b["dimensions"]["composure"],
            "switched_off": b["switched_off"], "index_equal": a["index"] == b["index"]}


def validate(seeds=None):
    rows = run_population(seeds)
    s = summarize(rows)
    by = s["by_profile"]
    cam = camera_offset_check()
    acc = accommodation_check()
    cam_shift = max(abs(c["focus_centered"] - c["focus_offset"]) for c in cam)
    naive_shift = statistics.mean(c["naive_centered"] - c["naive_offset"] for c in cam)
    protected = ("P02", "P07", "P08")
    checks = [
        ("V1", "distraction episodes: precision >= 80% and recall >= 80%",
         s["episode_precision_pct"] >= 80 and s["episode_recall_pct"] >= 80,
         f"P {s['episode_precision_pct']}% R {s['episode_recall_pct']}%"),
        ("V2", "focus tracks true attention (Spearman >= 0.85) and beats the naive baseline",
         s["spearman_focus_truth"] >= 0.85 and s["spearman_focus_truth"] > s["spearman_naive_truth"],
         f"{s['spearman_focus_truth']} vs naive {s['spearman_naive_truth']}"),
        ("V3", "thinker, camera-offset and low eye-contact profiles: mean focus error within 6 points",
         all(by[p]["focus_error"] is not None and abs(by[p]["focus_error"]) <= 6 for p in protected),
         ", ".join(f"{p} {by[p]['focus_error']:+} (naive {by[p]['naive_error']:+})" for p in protected)),
        ("V4", "false distractions for thinkers and low eye-contact <= 0.5 per 10 min",
         all(by[p]["false_per_10"] <= 0.5 for p in ("P02", "P08")),
         ", ".join(f"{p} {by[p]['false_per_10']}" for p in ("P02", "P08"))),
        ("V5", "camera 14 deg to the side moves focus by <= 3 points",
         cam_shift <= 3, f"max shift {round(cam_shift, 1)}; naive drops {round(naive_shift, 1)} on average"),
        ("V6", "poor video abstains (P10 100%), good video never abstains",
         by["P10"]["abstain_pct"] == 100 and all(by[p]["abstain_pct"] == 0 for p in PROFILES if p != "P10"),
         f"P10 {by['P10']['abstain_pct']}%"),
        ("V7", "reading-like gaze handed to Day 49 in >= 75% of P09, <= 5% elsewhere",
         by["P09"]["handoff_pct"] >= 75 and all(by[p]["handoff_pct"] <= 5 for p in PROFILES if p != "P09"),
         f"P09 {by['P09']['handoff_pct']}%, others max {max(by[p]['handoff_pct'] for p in PROFILES if p != 'P09')}%"),
        ("V8", "nervous start detected as settling (P04 >= 75%, focused P01 <= 25%)",
         by["P04"]["settles_pct"] >= 75 and by["P01"]["settles_pct"] <= 25,
         f"P04 {by['P04']['settles_pct']}%, P01 {by['P01']['settles_pct']}%"),
        ("V9", "fading profile recognised as fading in >= 60% of sessions",
         by["P05"]["patterns"].get("fading", 0) >= 0.6 * by["P05"]["n"], json.dumps(by["P05"]["patterns"])),
        ("V10", "declared tics switch the fidget indicator off without moving the index",
         acc["switched_off"] == ["N3"] and acc["index_equal"], json.dumps(acc)),
    ]
    return {"summary": s, "rows": rows, "camera_offset": cam, "accommodation": acc,
            "checks": [{"id": a, "check": b, "passed": bool(c), "detail": d} for a, b, c, d in checks],
            "passed": all(c for _, _, c, _ in checks)}


# ---------------------------------------------------------------------------
# 10) Self-tests
# ---------------------------------------------------------------------------
def selftest(verbose=True):
    res = []

    def check(name, cond, detail=""):
        res.append({"test": name, "passed": bool(cond), "detail": detail})
        if verbose:
            print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f" - {detail}" if detail else ""))

    check("dimension weights sum to 1", all(abs(sum(MAPPING[c]["weight"] for c in MAPPING if MAPPING[c]["dimension"] == d) - 1)
                                             < 1e-9 for d in DIMENSIONS))
    check("index weights sum to 1 and composure is not in the index",
          abs(sum(v["in_index"] for v in DIMENSIONS.values()) - 1) < 1e-9 and DIMENSIONS["composure"]["in_index"] == 0)
    check("every mapping curve is monotone and stays in 0-100",
          all(all(0 <= y <= 100 for _, y in m["anchors"]) and all(x0 < x1 for (x0, _), (x1, _) in zip(m["anchors"], m["anchors"][1:]))
              and (all(y0 <= y1 for (_, y0), (_, y1) in zip(m["anchors"], m["anchors"][1:])) or
                   all(y0 >= y1 for (_, y0), (_, y1) in zip(m["anchors"], m["anchors"][1:]))) for m in MAPPING.values()))
    check("map_value interpolates and clamps", round(map_value("F1", 0.86), 6) == 65.0 and map_value("F1", 0.1) == 0 and
          map_value("F2", 99) == 0, f"F1(0.86)={map_value('F1', 0.86)}")
    check("decision weight is 0", POLICY["decision_weight"] == 0.0)
    a = simulate_session("P03", 2, 6)
    b = simulate_session("P03", 2, 6)
    check("simulator is deterministic", a["frames"]["gx"] == b["frames"]["gx"] and a["truth"] == b["truth"])
    s1, beh1, rep1 = analyze_simulated("P01", 0, 10)
    s3, beh3, rep3 = analyze_simulated("P03", 0, 10)
    check("distracted profile scores lower focus than focused profile",
          beh3["scores"]["dimensions"]["focus"] < beh1["scores"]["dimensions"]["focus"] - 10,
          f"{beh3['scores']['dimensions']['focus']} < {beh1['scores']['dimensions']['focus']}")
    errs = d47.check_schema(rep1, BEHAVIOR_REPORT_SCHEMA)
    check("behaviour report validates against its schema", not errs, "; ".join(errs[:2]))
    bad = dict(rep1, summary=dict(rep1["summary"], decision_weight=0.3))
    check("schema rejects a non-zero decision weight", bool(d47.check_schema(bad, BEHAVIOR_REPORT_SCHEMA)))
    _, beh10, rep10 = analyze_simulated("P10", 0, 10)
    check("poor video abstains with no scores", beh10["scores"]["abstain"] and rep10["summary"]["index"] is None
          and rep10["insights"][0]["id"] == "I0")
    words = " ".join(x["insight"] for r in (rep1, rep3, rep10) for x in r["insights"]).lower()
    banned = ("anxious", "nervous candidate", "dishonest", "lying", "bored", "unmotivated", "confident", "happy", "sad")
    check("insight wording has no emotion or character labels", not any(w in words for w in banned))
    check("text report renders", "BEHAVIOUR SUMMARY" in render_text(rep3))
    tl = synthetic_timeline(5, 1)
    check("timeline phases are ordered and non-overlapping", all(x[2] <= y[1] + 1e-9 for x, y in zip(tl, tl[1:])))
    return res


# ---------------------------------------------------------------------------
# 11) CSV input (real recordings), document and CLI
# ---------------------------------------------------------------------------
def export_frames(sim, path):
    F, ph = sim["frames"], sim["phase"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(list(FRAME_FIELDS))
        for i in range(len(F["t"])):
            w.writerow([F["t"][i], ph[i]] + [F[k][i] for k in list(FRAME_FIELDS)[2:]])


def load_frames(path):
    F = {k: [] for k in FRAME_FIELDS if k != "phase"}
    phase = []
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            phase.append(row.get("phase") or "answer")
            for k in F:
                F[k].append(float(row.get(k) or 0))
    return F, phase


def build_document(seeds=None):
    scorer = d47.TechnicalScorer()
    v = validate(seeds)
    demos, isol = [], {}
    for c in d46.DEMO_CANDIDATES:
        packet, iso, _, _ = interview_packet(scorer, c["id"])
        packet["schema_errors"] = d47.check_schema(packet["behavior_report"], BEHAVIOR_REPORT_SCHEMA)
        packet["text"] = render_text(packet["behavior_report"]).split("\n")
        demos.append(packet)
        isol[c["id"]] = iso
    profile_reports = {}
    for pid in PROFILES:
        _, _, rep = analyze_simulated(pid, 0, VAL["minutes"])
        profile_reports[pid] = {"name": PROFILES[pid][0], "summary": rep["summary"], "pattern": rep["pattern"],
                                "insights": rep["insights"], "indicators": rep["indicators"]}
    tests = selftest(verbose=False)
    return {
        "schema": "zecpath/behavioral-signal-model/1.0", "version": VERSION, "model_version": MODEL_VERSION,
        "as_of": AS_OF.isoformat(),
        "sources": {"day47": {"file": "/".join(DAY47_FILE), "version": d47.VERSION,
                              "sha256_16": d46.file_sha(d47.__path_used__)},
                    "day46": {"version": d46.VERSION, "sha256_16": d46.file_sha(d46.__path_used__)}},
        "design": {"signals": SIGNALS, "gestures": GESTURES, "frame_fields": FRAME_FIELDS, "indicators": INDICATORS,
                   "policy": POLICY, "data_flow": [{"stage": a, "where": b, "retention": c} for a, b, c in DATA_FLOW]},
        "mapping_model": {"layers": ["L0 frames (device only)", "L1 quality gate", "L2 personal calibration",
                                     "L3 events", "L4 indicators", "L5 anchored sub-scores 0-100",
                                     "L6 dimensions, index, confidence, interval, insights"],
                          "detectors": DETECT, "mapping": {k: dict(v, anchors=[list(a) for a in v["anchors"]])
                                                           for k, v in MAPPING.items()},
                          "dimensions": DIMENSIONS, "index_bands": [{"from": a, "band": b} for a, b in INDEX_BANDS],
                          "accommodations": ACCOMMODATION_OFF, "mapping_sha": _mapping_sha()},
        "framework": {"insight_rules": [{"id": a, "when": b, "insight": c, "is_not": d} for a, b, c, d in INSIGHT_RULES],
                      "report_schema": BEHAVIOR_REPORT_SCHEMA,
                      "hooks": {"day46": "behavior_note event per turn with notes; FSM self-loop (state unchanged)",
                                "day47": "packet next to the technical report; recommendation from Day 47 rules only",
                                "day49": "reading-like off-screen gaze hand-off, person reviews"}},
        "profiles": {k: v[0] for k, v in PROFILES.items()},
        "profile_reports": profile_reports,
        "demo_packets": demos,
        "isolation": isol,
        "validation": {k: v[k] for k in ("summary", "camera_offset", "accommodation", "checks", "passed")}
        | {"rows": v["rows"]},
        "selftest": tests,
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description="Day 48 behavioral analysis framework")
    ap.add_argument("--json", default=None, help=f"output file (default: data/interview_ai_data/day_48/{OUT_FILE})")
    ap.add_argument("--analyze", metavar="PROFILE", help="simulate and analyse one profile (P01-P10)")
    ap.add_argument("--minutes", type=float, default=12.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--accommodate", nargs="*", default=[], choices=list(ACCOMMODATION_OFF))
    ap.add_argument("--report", metavar="CANDIDATE", help="behaviour report for a Day 46/47 demo candidate (T01-T05)")
    ap.add_argument("--export-frames", nargs=2, metavar=("PROFILE", "CSV"))
    ap.add_argument("--frames", metavar="CSV", help="analyse recorded per-frame features")
    ap.add_argument("--signals", action="store_true")
    ap.add_argument("--mapping", action="store_true")
    ap.add_argument("--validate", type=int, metavar="SEEDS")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args(argv)
    if a.selftest:
        r = selftest()
        return 0 if all(x["passed"] for x in r) else 1
    if a.signals:
        for k, s in SIGNALS.items():
            print(f"{s['name']}\n  measured: {s['measured_by']}\n  indicates: {'; '.join(s['can_indicate'])}"
                  f"\n  never: {'; '.join(s['cannot_indicate'])}\n  confounds: {'; '.join(s['confounds'])}\n")
        return 0
    if a.mapping:
        for c, m in MAPPING.items():
            print(f"{c} {m['dimension']:<10} w{m['weight']:.2f} {m['indicator']:<24} {m['baseline']:<22} "
                  + "  ".join(f"{x:g}->{y}" for x, y in m["anchors"]))
        return 0
    if a.analyze:
        if a.analyze not in PROFILES:
            print(f"unknown profile; choose from {', '.join(PROFILES)}")
            return 2
        sim, beh, rep = analyze_simulated(a.analyze, a.seed, a.minutes, a.accommodate)
        print(render_text(rep))
        t = sim["truth"]
        print(f"  truth: on-task {t['on_task_ratio']}, distractions {t['distractions_per_10min']}/10 min "
              f"(detected on-task {beh['indicators']['on_task_ratio']})")
        return 0
    if a.export_frames:
        pid, path = a.export_frames
        export_frames(simulate_session(pid, a.seed, a.minutes), path)
        print(f"wrote {path}")
        return 0
    if a.frames:
        F, phase = load_frames(a.frames)
        beh = BehaviorAnalyzer(a.accommodate).analyze(F, phase)
        tl = [(phase[0], 0.0, F["t"][-1] + 0.1, "session")]
        print(render_text(build_behavior_report(beh, os.path.basename(a.frames), "recorded features", tl)))
        return 0
    if a.report:
        if a.report not in DEMO_BEHAVIOR:
            print("unknown demo candidate; choose T01-T05")
            return 2
        packet, iso, _, _ = interview_packet(d47.TechnicalScorer(), a.report)
        print(f"TECHNICAL (Day 47): {packet['technical_summary']['headline']} -> "
              f"{packet['technical_summary']['recommendation']}")
        print(render_text(packet["behavior_report"]))
        print(f"  hooks: {iso['behavior_note_events']} behavior_note events, state unchanged {iso['state_unchanged_on_note']},"
              f" technical outcome unchanged {iso['technical_summary_equal'] and iso['grades_equal']}")
        return 0
    if a.validate:
        v = validate(a.validate)
        for c in v["checks"]:
            print(f"  [{'PASS' if c['passed'] else 'FAIL'}] {c['id']} {c['check']} - {c['detail']}")
        s = v["summary"]
        for pid, b in s["by_profile"].items():
            print(f"  {pid} {b['name']:<30} truth {b['true_on_task']:.3f} oracle {b['oracle_focus']:>5} focus "
                  f"{b['focus']} naive {b['naive_focus']} false/10 {b['false_per_10']} {b['patterns']}")
        return 0 if v["passed"] else 1
    doc = build_document()
    out = a.json or os.path.join(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "interview_ai_data", "day_48"), OUT_FILE)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=1, ensure_ascii=False)
    s = doc["validation"]["summary"]
    print(f"Day 48 behavioral analysis framework {VERSION} -> {out}")
    print(f"  {s['sessions']} simulated sessions: episodes P/R {s['episode_precision_pct']}/{s['episode_recall_pct']}%, "
          f"Spearman focus {s['spearman_focus_truth']} vs naive {s['spearman_naive_truth']}; checks "
          f"{sum(c['passed'] for c in doc['validation']['checks'])}/{len(doc['validation']['checks'])}; self-tests "
          f"{sum(t['passed'] for t in doc['selftest'])}/{len(doc['selftest'])}")
    for p in doc["demo_packets"]:
        b = p["behavior_report"]["summary"]
        iso = doc["isolation"][p["candidate"]]
        print(f"  {p['candidate']} {p['technical_summary']['recommendation']:<8} | behaviour {b['index']} {b['band']} "
              f"({b['confidence']}); notes {iso['behavior_note_events']}, technical unchanged "
              f"{iso['technical_summary_equal'] and iso['grades_equal']}")
    ok = doc["validation"]["passed"] and all(t["passed"] for t in doc["selftest"]) and \
        all(i["technical_summary_equal"] and i["grades_equal"] for i in doc["isolation"].values())
    return 0 if ok else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SetupError as exc:
        print(f"setup error: {exc}")
        sys.exit(2)
