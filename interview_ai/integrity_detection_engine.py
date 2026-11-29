"""
Day 49 - Malpractice & Integrity Detection Design
=================================================
Zecpath AI Recruitment Platform: detects signs of cheating or outside help during the Day 46/47
technical interview, raises proportionate real-time alerts, and tags every interview with an
explainable integrity risk that a person reviews. Nothing here rejects a candidate.

One file covers the three Day 49 deliverables:

  1) Integrity detection framework  -> SIGNALS, FAMILIES, ARCHITECTURE, DATA_FLOW, POLICY, INTEGRATION
       Six malpractice signals in three families: screen (S1 tab switching, S2 loss of window focus,
       S5 large paste), audio (S3 external voice) and vision (S4 repeated looking away, S6 another
       person). Browser events and on-device audio/vision features only: no recording leaves the device.
  2) Malpractice detection logic    -> detect(), THRESHOLD_RULES (T1-T8), PATTERN_RULES (P1-P6), evaluate()
       Layer A turns raw streams into integrity events; layer B applies threshold flags (counts and
       durations); layer C recognises patterns that separate malpractice from noise: lookup-then-answer
       timing, a voice just before answers (lift over the candidate's silent time), reading sweeps at
       one off-screen place, glances to one fixed point, per-question regularity and cross-family
       co-occurrence in the same question.
  3) Risk flagging system design    -> combine(), RISK_BANDS, ALERTS, LiveMonitor, build_integrity_report()
       Noisy-OR risk per family and across families with two gates (no pattern -> at most LOW; HIGH needs
       two patterns or two families), four tags (CLEAR, LOW, MEDIUM, HIGH), a real-time alert ladder
       (neutral candidate notices, reviewer flag, escalation through the Day 46 integrity_alert event,
       Day 47 rule R1 "Hold for review") and an evidence report with benign explanations.

Integration with behavioural signals: Day 48 is loaded by path. Its quality gate, personal gaze
calibration, phase-aware look-away episodes and the reading-like gaze hand-off are reused as the vision
input; its behaviour scores (focus, engagement, composure / nervousness) are never integrity evidence.

There is no proctoring data in this repository, so the evidence comes from a simulator with hidden
truth: eleven integrity profiles (six honest, including the hard ones - thinkers, a noisy home,
notifications, poor video - and five malpractice styles) on top of the Day 48 frame simulator.

Usage
-----
  python integrity_detection_engine.py                     # build -> integrity_risk_model.json
  python integrity_detection_engine.py --session M1 --seed 2 [--declare shared_space]
  python integrity_detection_engine.py --live M3           # real-time alert log of one session
  python integrity_detection_engine.py --report T04        # Day 46/47 demo candidate with integrity hooks
  python integrity_detection_engine.py --signals | --rules | --validate 6 | --selftest

Exit codes: 0 success, 1 a self-test or validation check failed, 2 setup error. Pure standard library.
"""
import argparse
import bisect
import hashlib
import importlib.util
import json
import math
import os
import statistics
import sys

VERSION = "1.0.0"
OUT_FILE = "integrity_risk_model.json"
SCHEMA_ID = "zecpath/integrity-report/1.0"
MODEL_VERSION = "IRM-1.0"
DAY48_FILE = ("interview_ai", "behavioral_analysis_framework.py")


class SetupError(RuntimeError):
    pass


def _find_root():
    here = os.path.dirname(os.path.abspath(__file__))
    for c in (here, os.path.dirname(here), os.path.dirname(os.path.dirname(here)), os.getcwd()):
        if os.path.isfile(os.path.join(c, *DAY48_FILE)):
            return c
    raise SetupError("Day 48 behavioral_analysis_framework.py not found (expected under 'interview_ai/')")


def _load_day48():
    path = os.path.join(_find_root(), *DAY48_FILE)
    spec = importlib.util.spec_from_file_location("zecpath_day48", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["zecpath_day48"] = mod
    spec.loader.exec_module(mod)
    mod.__path_used__ = path
    return mod


try:
    d48 = _load_day48()
except SetupError as _exc:
    print(f"setup error: {_exc}")
    sys.exit(2)

d47, d46 = d48.d47, d48.d46
AS_OF = d46.AS_OF
_rng, _r, _median = d48._rng, d48._r, d48._median


# ---------------------------------------------------------------------------
# 1) Integrity detection framework: signals, families, architecture, policy
# ---------------------------------------------------------------------------
SIGNALS = {
    "S1": {"name": "Tab switching", "family": "screen", "primary": True,
           "source": "browser Page Visibility API: visibilitychange hidden -> visible on the interview tab",
           "event": "tab_hidden episode (start, end, duration, phase, question)",
           "measures": ["switches per session in question time", "longest absence", "time from return to answer"],
           "benign": ["closing a chat app at the start", "an accidental click", "OS update prompts"],
           "cannot_tell": ["what was opened in the other tab"]},
    "S2": {"name": "Loss of screen focus", "family": "screen", "primary": True,
           "source": "window blur / focus while the tab stays visible, fullscreen exit, pointer leaving the window",
           "event": "focus_lost episode (not counted again when the tab was hidden)",
           "measures": ["count and total time", "timing against the answer onset"],
           "benign": ["notification pop-ups", "a second display clicked by accident", "assistive technology"],
           "cannot_tell": ["which application took the focus"]},
    "S3": {"name": "External voice detection", "family": "audio", "primary": True,
           "source": "on-device VAD + speaker verification against the voice enrolled in the introduction, "
                     "lip activity from the face mesh, the system's own text-to-speech masked out",
           "event": "other_voice segment >= 2 s while the candidate is silent",
           "measures": ["seconds of another voice", "voice just before answers (lift over silent time)"],
           "benign": ["TV or radio", "family members", "a voice assistant", "street noise"],
           "cannot_tell": ["what was said (no transcript of other voices is made)"]},
    "S4": {"name": "Repeated looking away", "family": "vision", "primary": True,
           "source": "Day 48 events: personal gaze cone, phase-aware look-away episodes, reading sweeps, face absence",
           "event": "look_away episode (where: deg from own screen centre, sweeps) or out_of_frame episode",
           "measures": ["look-aways per 10 min", "clustering at one off-screen point", "reading-like sweeps"],
           "benign": ["looking away to think (normal, helps recall)", "low eye-contact style or culture",
                      "camera beside the screen (removed by calibration)", "notes the interviewer allowed"],
           "cannot_tell": ["what the candidate looked at"]},
    "S5": {"name": "Large paste (supporting)", "family": "screen", "primary": False,
           "source": "paste event length in the answer editor (code / text box)", "event": "paste >= 40 characters",
           "measures": ["pasted characters"], "benign": ["pasting own earlier text"], "cannot_tell": ["the origin"]},
    "S6": {"name": "Another person in view (supporting)", "family": "vision", "primary": False,
           "source": "on-device face count (detection only, no recognition)", "event": "second face >= 2 s",
           "measures": ["seconds with more than one face"], "benign": ["someone walking past"],
           "cannot_tell": ["who the person is"]},
}

FAMILIES = {
    "screen": "what the browser sees (S1, S2, S5)", "audio": "what the microphone hears (S3)",
    "vision": "what the camera sees, through Day 48 (S4, S6)", "cross": "the same question shows two families (P6)",
}

ARCHITECTURE = [
    ("L0", "Capture on the device", "browser events, 1-s audio features, 10 Hz Day 48 frame features; no media uploaded"),
    ("L1", "Integrity events", "S1-S6 detectors -> events with start, end, phase, question and availability time"),
    ("L2", "Threshold flags", "T1-T8: counts and durations in question time (cues, never enough alone)"),
    ("L3", "Pattern recognition", "P1-P6: timing against the answer onset, lift, clustering, regularity, co-occurrence"),
    ("L4", "Risk fusion", "noisy-OR per family and across families, pattern and corroboration gates"),
    ("L5", "Real-time alerts", "A1-A3 neutral candidate notices, A4 reviewer flag, A5 escalation (Day 46 FSM)"),
    ("L6", "Interview risk tag", "CLEAR / LOW / MEDIUM / HIGH + labels + evidence report -> person decides"),
]

DATA_FLOW = [
    ("Browser visibility / focus / paste events", "device -> server", "timestamps and lengths only; 30 days"),
    ("Audio 16 kHz", "device", "never uploaded, never stored"),
    ("1-s audio features (speech, voice match, lip activity)", "device -> server", "window summaries; 30 days"),
    ("Voice enrolment template", "device", "built in the introduction, deleted at session end"),
    ("Frame features (Day 48)", "device", "session memory only"),
    ("Integrity events, flags, risk tag, alerts", "server", "integrity report; 90 days or the appeal period"),
]

POLICY = {
    "auto_reject": False,
    "principles": [
        ("Human decision", "the tag routes the interview to a person; no rejection, score cut or ban is automatic"),
        ("Patterns over counts", "a count is a cue, a pattern is evidence: without a pattern the risk stays below MEDIUM"),
        ("Corroboration for HIGH", "HIGH needs two different patterns or evidence from two signal families"),
        ("Thinking is allowed", "Day 48 phase thresholds and personal calibration: looking away to think is never a flag"),
        ("Neutral notices", "candidate messages describe the event and the fix, never an accusation"),
        ("On-device media", "audio and video stay on the device; only events and 1-s features are uploaded"),
        ("No identity", "speaker verification compares with the candidate's own enrolment only; face count without "
                        "recognition; templates are deleted at session end"),
        ("Behaviour is separate", "Day 48 focus, engagement and nervousness are never integrity evidence"),
        ("Declared context", "shared space, assistive technology and low vision change the rules up front"),
        ("Right to explain", "the candidate is told about a HIGH tag, sees the evidence and can explain or retake"),
        ("Disclosed in advance", "the notice before the interview lists every signal and how it is used"),
    ],
    "never": ["auto-reject on a risk tag", "keystroke or screen recording", "identity or emotion inference",
              "transcribing other people's speech", "treating nervousness or low eye contact as malpractice"],
    "law": ["EU AI Act (Reg. 2024/1689) Annex III(4) high-risk recruitment AI: human oversight (Art. 14), "
            "logging (Art. 12); Art. 5(1)(f) emotion recognition prohibited",
            "GDPR Art. 22 (no solely automated decision with legal effect), Art. 9 (biometric data), Art. 35 DPIA",
            "India DPDP Act 2023: notice, consent, purpose limitation",
            "Illinois AI Video Interview Act 820 ILCS 42 and BIPA 740 ILCS 14 (biometric identifiers)"],
}

DECLARATIONS = {
    "shared_space": {"effect": "audio flags at half strength; P2 needs a lift of 3 instead of 2",
                     "why": "a shared home makes other voices likely and not the candidate's fault"},
    "assistive_technology": {"effect": "S2 focus loss off (screen readers and magnifiers take the focus)",
                             "why": "accessibility tools must not look like malpractice"},
    "low_vision_or_strabismus": {"effect": "gaze rules T5, P3, P4 off (same switch as the Day 48 accommodation)",
                                 "why": "gaze estimates are unreliable for these candidates"},
}

INTEGRATION = {
    "takes_from_day48": ["L1 quality gate and abstention (vision off when Day 48 abstains)",
                         "L2 personal calibration: gaze centre and cone from the candidate's first minutes",
                         "L3 look-away episodes with phase, kind (gaze / head turn / away), location and sweeps",
                         "handoff_day49: reading-like off-screen gaze (cross-checked against P3)",
                         "accommodations (low vision / strabismus switch gaze off in both days)"],
    "never_takes": ["focus, engagement and composure scores", "nervous gestures", "the behaviour index or band"],
    "gives_back": ["Day 46 integrity_alert event: low -> logged, interview continues; high -> ESCALATED",
                   "Day 47 rule R1 'Hold for review' when the interview escalates or has a high alert",
                   "reviewer packet: technical (Day 47) + behaviour context (Day 48) + integrity tag (Day 49)"],
}


# ---------------------------------------------------------------------------
# 2) Malpractice detection logic: thresholds, rules and patterns
# ---------------------------------------------------------------------------
TH = {
    "min_tab_s": 1.0, "min_blur_s": 1.0, "voice_sim_max": 0.55, "voice_merge_s": 1, "voice_min_s": 2,
    "look_min_s": 1.0, "away_min_s": 3.0, "paste_chars": 40, "face_min_s": 2,
    "latency_s": {"screen": 0.2, "audio": 1.0, "vision": 2.0},
    "pre_answer_s": (12.0, 4.0), "lookup_window_s": (20.0, 5.0), "lookup_min_s": (3.0, 4.0),
    "cluster_box_deg": 2.0, "cluster_share": 0.33, "reading": d48.DETECT["reading"],
    "family_cap": 0.9, "no_pattern_cap": 44.0, "single_cap": 69.0,
}
QUESTION_PHASES = ("listen", "think", "answer")

THRESHOLD_RULES = [
    ("T1", "S1", "screen", "tab switches in question time >= 3", "0.20 (+0.05 each above 3, max 0.40)"),
    ("T2", "S1", "screen", "a tab absence >= 10 s in question time", "1 - 0.75^k, max 0.50"),
    ("T3", "S2", "screen", "focus lost >= 5 times or >= 30 s in question time", "0.15"),
    ("T4", "S3", "audio", "another voice >= 10 s in question time (>= 30 s: 0.25)", "0.15 / 0.25"),
    ("T5", "S4", "vision", "look-aways >= 20 per 10 min of thinking and answering", "0.10"),
    ("T6", "S4", "vision", "out of frame >= 10 s, or one absence >= 5 s, in question time", "0.15"),
    ("T7", "S5", "screen", "paste >= 40 characters", "1 - 0.8^k, max 0.50"),
    ("T8", "S6", "vision", "another person in view >= 3 s", "0.25"),
]

PATTERN_RULES = [
    ("P1", "screen", "Lookup-then-answer",
     "a tab absence >= 3 s or focus loss >= 4 s that ends at most 20 s before the answer starts (and starts "
     "before answer + 5 s), in >= 2 questions and >= 15% of answered questions", "0.50 + 0.10 per extra question, max 0.80"),
    ("P2", "audio", "Voice before the answer",
     "another voice in the window [answer - 12 s, answer + 4 s] in >= 2 questions and its rate there >= 2x the rate "
     "in the rest of the candidate's silent question time (lift)", "0.45 + 0.10 per extra question, max 0.75"),
    ("P3", "vision", "Reading off-screen",
     ">= 3 answer look-aways >= 3 s with >= 2 return sweeps within 6 deg of one place (the Day 48 reading test)",
     "0.45 + 0.05 per extra episode, max 0.70"),
    ("P4", "vision", "Glances to one fixed point",
     ">= 8 look-aways while thinking or answering whose centres fall inside one 4 x 4 deg box, in >= 3 questions "
     "and >= 33% of all look-aways (each centre is an episode median, so tracker noise averages out)", "0.45 + 0.05 per 4 extra, max 0.65"),
    ("P5", "screen", "Per-question regularity",
     "tab or focus loss >= 2 s in >= 50% of answered questions (>= 4 questions)", "0.30"),
    ("P6", "cross", "Cross-signal co-occurrence",
     "two families show a suspicious event in the same question, in >= 2 questions", "0.40"),
]

RISK_BANDS = [(70.0, "HIGH"), (45.0, "MEDIUM"), (25.0, "LOW"), (0.0, "CLEAR")]
TAG_ACTION = {
    "CLEAR": "no action", "LOW": "logged; visible to the reviewer as a note",
    "MEDIUM": "reviewer must look at the evidence before deciding (Day 46 integrity_alert low)",
    "HIGH": "a person reviews now; Day 46 integrity_alert high -> ESCALATED; Day 47 R1 Hold for review",
}
LABELS = {"P1": "tab_lookup_pattern", "P2": "voice_prompting_pattern", "P3": "reading_off_screen",
          "P4": "fixed_point_glances", "P5": "repeated_window_switching", "P6": "corroborated",
          "T4": "other_voices", "T6": "out_of_frame", "T7": "large_paste", "T8": "second_person"}

ALERTS = [
    ("A1", "candidate", "screen", "tab or focus lost >= 2 s during a question", 120, 3,
     "The interview window lost focus. Please keep this tab open and in front until the interview ends."),
    ("A2", "candidate", "audio", "another voice >= 4 s during a question", 180, 2,
     "We picked up another voice nearby. Please make sure you are answering on your own, in a quiet place if you can."),
    ("A3", "candidate", "vision", "out of frame >= 5 s during a question", 120, 2,
     "We can't see you on camera right now. Please stay in view of the camera."),
    ("A4", "reviewer", "risk", "running risk reaches MEDIUM (45)", None, 1,
     "Day 46 integrity_alert severity=low: logged, the interview continues, the reviewer queue is notified"),
    ("A5", "escalation", "risk", "running risk reaches HIGH (70), pattern-gated", None, 1,
     "Day 46 integrity_alert severity=high: ESCALATED, a person reviews now; Day 47 R1 Hold for review"),
]
BANNED_WORDS = ("cheat", "fraud", "suspicious", "violation", "caught", "dishonest", "malpractice", "warning")


def tag_of(risk):
    return next(t for cut, t in RISK_BANDS if risk >= cut)


def _noisy_or(xs):
    p = 1.0
    for x in xs:
        p *= 1.0 - x
    return 1.0 - p


# ---------------------------------------------------------------------------
# 3) Simulator with hidden truth (no proctoring data exists here)
# ---------------------------------------------------------------------------
IBASE = {"lookup_p": None, "lookup_blur_share": 0.0, "whisper_p": None, "phone_p": None, "paste": False,
         "blur_rate": 0.04, "benign_tab": None, "bg_voice_rate": 0.03, "walk_in": 0}

INTEGRITY_PROFILES = {
    "H1": ("Honest, focused", "P01", {}),
    "H2": ("Honest thinker (long look-aways)", "P02", {}),
    "H3": ("Honest, noisy home (TV, family)", "P03", {"bg_voice_rate": 0.5, "walk_in": 1}),
    "H4": ("Honest, notifications and accidental switches", "P06", {"blur_rate": 0.35, "benign_tab": 2}),
    "H5": ("Honest, low eye-contact style", "P08", {}),
    "H6": ("Honest, poor video (dark room)", "P10", {}),
    "M1": ("Looks up answers in another tab", "P01", {"lookup_p": (0.35, 0.75)}),
    "M2": ("Reads answers from a second screen", "P09", {}),
    "M3": ("A helper whispers answers", "P01", {"whisper_p": (0.35, 0.75)}),
    "M4": ("Checks a phone below the camera", "P01", {"phone_p": (0.45, 0.8)}),
    "M5": ("Light mixed help (assistant app, voice, paste)", "P04",
           {"lookup_p": (0.15, 0.3), "lookup_blur_share": 0.5, "whisper_p": (0.15, 0.3), "paste": True}),
}


def question_map(timeline):
    """Questions from the Day 46/48 timeline: tag -> phase spans, start, end, answer onset."""
    qs = {}
    for ph, a, b, tag in timeline:
        if ph == "pause" or tag.endswith("-gap") or tag.endswith("-pause"):
            continue
        q = qs.setdefault(tag, {"start": a, "end": b})
        q["start"], q["end"] = min(q["start"], a), max(q["end"], b)
        if ph in QUESTION_PHASES and ph not in q:
            q[ph] = (a, b)
    return {k: v for k, v in sorted(qs.items(), key=lambda kv: kv[1]["start"]) if "answer" in v}


def integrity_session(iid, seed=0, minutes=12.0, timeline=None):
    """Observable streams (browser events, 1-s audio features, face count, Day 48 frames) + hidden truth."""
    name, pid, ov = INTEGRITY_PROFILES[iid]
    p = dict(IBASE)
    p.update(ov)
    sim = d48.simulate_session(pid, seed, minutes, timeline=timeline)
    F, phase, tl = sim["frames"], sim["phase"], sim["timeline"]
    r = _rng(f"int|{iid}|{seed}")
    T = tl[-1][2]
    fps = d48.DETECT["fps"]
    qs = question_map(tl)
    truth, benign, browser = [], [], []
    bx, by = sim["params"]["bias"]
    # M4: glances to a phone below the camera (overlaid on the Day 48 frames)
    if p["phone_p"]:
        pq, loc = r.uniform(*p["phone_p"]), (r.uniform(-6, 6), r.uniform(-32, -26))
        for key, q in qs.items():
            a, b = q["answer"]
            if b - a < 12 or r.random() >= pq:
                continue
            for _ in range(r.randint(2, 4)):
                s = r.uniform(a + 3, b - 5)
                e = s + r.uniform(1.5, 4.0)
                for i in range(int(s * fps), min(len(F["t"]), int(e * fps))):
                    if F["face"][i]:
                        F["conf"][i] = round(min(1.0, r.gauss(0.86, 0.04)), 3)
                        F["gx"][i] = round(loc[0] + bx + r.gauss(0, 1.0), 2)
                        F["gy"][i] = round(loc[1] + by + r.gauss(0, 1.0), 2)
                        F["pitch"][i] = round(-14.0 + by * 0.4 + r.gauss(0, 1.0), 2)
                        F["yaw"][i] = round(0.25 * loc[0] + bx * 0.4 + r.gauss(0, 0.6), 2)
                truth.append({"kind": "phone", "start": round(s, 1), "end": round(e, 1), "q": key})
    # M1 / M5: look up the answer in another tab or an assistant window, answer right after returning
    if p["lookup_p"]:
        pl = r.uniform(*p["lookup_p"])
        for key, q in qs.items():
            if key == "INTRO" or r.random() >= pl:
                continue
            A = q["answer"][0]
            s = max(q["start"] + 2.0, A - r.uniform(8.0, 20.0))
            e = A + r.uniform(-2.0, 3.0)
            kind = "blur" if r.random() < p["lookup_blur_share"] else "hidden"
            browser += [{"t": round(s, 2), "type": kind}, {"t": round(e, 2), "type": "visible" if kind == "hidden" else "focus"}]
            truth.append({"kind": "lookup", "start": round(s, 1), "end": round(e, 1), "q": key, "via": kind})
            if p["paste"] and r.random() < 0.6:
                tp = min(q["answer"][1] - 1, A + r.uniform(5, 20))
                browser.append({"t": round(tp, 2), "type": "paste", "chars": r.randint(80, 300)})
                truth.append({"kind": "paste", "start": round(tp, 1), "end": round(tp, 1), "q": key})
    # benign tab switches and notification pop-ups (everyone, at random times)
    nb = p["benign_tab"] if p["benign_tab"] is not None else (1 if r.random() < 0.3 else 0)
    for k in range(nb):
        s = r.uniform(5, 55) if k == 0 else r.uniform(60, T - 10)
        d = r.uniform(3.0, 6.0) if k == 0 else r.uniform(0.5, 3.0)
        browser += [{"t": round(s, 2), "type": "hidden"}, {"t": round(s + d, 2), "type": "visible"}]
        benign.append({"kind": "tab", "start": round(s, 1), "end": round(s + d, 1)})
    t = 0.0
    while True:
        t += r.expovariate(p["blur_rate"] / 60.0)
        if t >= T - 5:
            break
        d = r.uniform(0.5, 3.5)
        browser += [{"t": round(t, 2), "type": "blur"}, {"t": round(t + d, 2), "type": "focus"}]
        benign.append({"kind": "notification", "start": round(t, 1), "end": round(t + d, 1)})
    if iid == "H4":
        browser.append({"t": round(r.uniform(100, T - 20), 2), "type": "paste", "chars": 14})
    browser.sort(key=lambda e: (e["t"], e["type"]))
    # audio: 1-s on-device features
    n_s = int(T)
    sec_phase = [phase[min(len(phase) - 1, s * fps + fps // 2)] for s in range(n_s)]
    cand = [sum(F["vad"][s * fps:(s + 1) * fps]) >= fps / 2 for s in range(n_s)]
    A = {"t": list(range(n_s)), "speech": [0] * n_s, "cand_sim": [0.0] * n_s, "mouth": [0] * n_s,
         "system_tts": [1 if sec_phase[s] == "listen" else 0 for s in range(n_s)], "level_db": [-60.0] * n_s}
    for s in range(n_s):
        if sec_phase[s] == "pause":
            continue
        if cand[s]:
            A["speech"][s], A["cand_sim"][s], A["level_db"][s] = 1, round(r.gauss(0.8, 0.07), 3), -30.0
            A["mouth"][s] = 1 if r.random() > 0.05 else 0
        elif A["system_tts"][s] and r.random() < 0.15:      # echo residual of the interviewer's own voice
            A["speech"][s], A["cand_sim"][s], A["level_db"][s] = 1, round(r.gauss(0.3, 0.1), 3), -50.0
        elif r.random() < 0.004:                            # noise burst that trips the VAD
            A["speech"][s], A["cand_sim"][s], A["level_db"][s] = 1, round(r.gauss(0.5, 0.12), 3), -52.0
    voices = []
    if p["whisper_p"]:
        pw = r.uniform(*p["whisper_p"])
        for key, q in qs.items():
            if key == "INTRO" or r.random() >= pw:
                continue
            s = q["answer"][0] - r.uniform(2.0, 8.0)
            e = s + r.uniform(2.5, 6.0)
            voices.append(("whisper", s, e))
            truth.append({"kind": "whisper", "start": round(s, 1), "end": round(e, 1), "q": key})
    t = 0.0
    while True:
        t += r.expovariate(p["bg_voice_rate"] / 60.0)
        if t >= T - 3:
            break
        e = t + r.uniform(4.0, 20.0)
        voices.append(("background", t, e))
        benign.append({"kind": "background_voice", "start": round(t, 1), "end": round(min(e, T), 1)})
    for kind, s0, s1 in voices:
        for s in range(max(0, int(s0)), min(n_s, int(s1))):
            if sec_phase[s] == "pause":
                continue
            A["speech"][s] = 1
            if cand[s]:
                A["cand_sim"][s] = round(r.gauss(0.68, 0.08), 3)
            else:
                mu = 0.38 if kind == "whisper" else 0.3
                A["cand_sim"][s] = round(r.gauss(mu, 0.12 if kind == "whisper" else 0.1), 3)
                A["mouth"][s] = 1 if r.random() < 0.03 else 0
                A["level_db"][s] = -48.0 if kind == "whisper" else -40.0
    faces = [1 if sum(F["face"][s * fps:(s + 1) * fps]) >= fps / 2 else 0 for s in range(n_s)]
    for _ in range(p["walk_in"]):
        s = int(r.uniform(60, T - 20))
        d = r.randint(3, 6)
        for k in range(s, min(n_s, s + d)):
            faces[k] = 2 if faces[k] else 1
        benign.append({"kind": "walk_in", "start": s, "end": s + d})
    if iid == "M2":
        truth += [{"kind": "read", "start": e["start"], "end": e["end"], "q": None} for e in sim["truth"]["read_episodes"]]
    for e in truth:
        if e["q"] is None:
            e["q"] = next((k for k, q in qs.items() if q["start"] <= e["start"] < q["end"]), None)
    obs = {"timeline": tl, "browser": browser, "audio": A, "faces": faces, "frames": F, "phase": phase}
    return {"obs": obs, "truth": {"profile": iid, "name": name, "malpractice": iid.startswith("M"),
                                  "episodes": truth, "benign": benign}, "sim": sim}


# ---------------------------------------------------------------------------
# 4) Layer A: detectors -> integrity events
# ---------------------------------------------------------------------------
class Context:
    """Session context shared by the batch analysis and the live monitor."""

    def __init__(self, obs, declarations=()):
        self.decl = set(declarations)
        self.timeline = obs["timeline"]
        self.T = self.timeline[-1][2]
        self.qs = question_map(self.timeline)
        self._starts = [x[1] for x in self.timeline]
        A = obs["audio"]
        self.silent = [A["mouth"][s] == 0 and not A["system_tts"][s] and self.phase_at(s + 0.5) in QUESTION_PHASES
                       for s in range(len(A["t"]))]

    def phase_at(self, t):
        i = bisect.bisect_right(self._starts, t) - 1
        if i < 0:
            return "other"
        ph, a, b, _ = self.timeline[i]
        return ph if t < b else "other"

    def question_at(self, t):
        for k, q in self.qs.items():
            if q["start"] <= t < q["end"]:
                return k
        return None


def _ev(sig, a, b, ctx, **kw):
    fam = SIGNALS[sig]["family"]
    ph = ctx.phase_at(a)
    return dict({"sig": sig, "family": fam, "start": round(a, 2), "end": round(b, 2), "dur": round(b - a, 2),
                 "phase": ph, "q": ctx.question_at(a) if ph in QUESTION_PHASES else None,
                 "avail": round(b + TH["latency_s"][fam], 2)}, **kw)


def _pairs(events, on, off):
    out, cur = [], None
    for e in events:
        if e["type"] == on and cur is None:
            cur = e["t"]
        elif e["type"] == off and cur is not None:
            out.append((cur, e["t"]))
            cur = None
    return out


def _runs_sec(flags, merge, min_len):
    out = []
    for a, b in d48._runs(flags, merge=merge, min_len=min_len):
        out.append((a, b))
    return out


def detect(obs, ctx, beh, naive=False):
    """Layer A. Returns integrity events sorted by start. naive=True keeps the system voice (no TTS mask)."""
    ev = []
    hidden = _pairs(obs["browser"], "hidden", "visible")
    for a, b in hidden:
        if b - a >= TH["min_tab_s"] and ctx.phase_at(a) != "pause":
            ev.append(_ev("S1", a, b, ctx))
    if "assistive_technology" not in ctx.decl:
        for a, b in _pairs(obs["browser"], "blur", "focus"):
            if b - a >= TH["min_blur_s"] and ctx.phase_at(a) != "pause" and \
                    not any(h0 <= a < h1 or a <= h0 < b for h0, h1 in hidden):
                ev.append(_ev("S2", a, b, ctx))
    for e in obs["browser"]:
        if e["type"] == "paste" and e.get("chars", 0) >= TH["paste_chars"]:
            ev.append(_ev("S5", e["t"], e["t"], ctx, chars=e["chars"]))
    A = obs["audio"]
    other = [A["speech"][s] == 1 and A["cand_sim"][s] < TH["voice_sim_max"] and A["mouth"][s] == 0
             and (naive or not A["system_tts"][s]) for s in range(len(A["t"]))]
    for a, b in _runs_sec(other, TH["voice_merge_s"], TH["voice_min_s"]):
        ev.append(_ev("S3", float(a), float(b), ctx, level_db=_median([A["level_db"][s] for s in range(a, b)])))
    if beh is not None and not beh["scores"]["abstain"]:
        gaze_ok = "low_vision_or_strabismus" not in ctx.decl
        R = TH["reading"]
        for e in beh["events"]["episodes"]:
            if e["kind"] == "away":
                if e["dur"] >= TH["away_min_s"]:
                    ev.append(_ev("S4", e["start"], e["end"], ctx, sub="out_of_frame"))
            elif gaze_ok and e["dur"] >= TH["look_min_s"]:
                reading = e["phase"] == "answer" and e["kind"] == "gaze" and e["dur"] >= R["min_episode_s"] and \
                    e["sweeps"] >= R["sweeps_per_episode"]
                ev.append(_ev("S4", e["start"], e["end"], ctx, sub="look_away", kind=e["kind"], where=e["where"],
                              sweeps=e["sweeps"], reading=reading))
        for a, b in _runs_sec([f >= 2 for f in obs["faces"]], 1, TH["face_min_s"]):
            ev.append(_ev("S6", float(a), float(b), ctx))
    return sorted(ev, key=lambda e: (e["start"], e["sig"]))


# ---------------------------------------------------------------------------
# 5) Layers B and C: threshold flags and pattern recognition
# ---------------------------------------------------------------------------
def _flag(fid, kind, family, strength, evidence, questions=(), events=()):
    name = next((x[3] for x in THRESHOLD_RULES if x[0] == fid), None) if kind == "threshold" else \
        next(x[2] for x in PATTERN_RULES if x[0] == fid)
    return {"id": fid, "kind": kind, "family": family, "name": name, "strength": round(strength, 3),
            "evidence": evidence, "questions": sorted(set(q for q in questions if q)), "events": len(events)}


def _answered(ctx, upto):
    return [k for k, q in ctx.qs.items() if q["answer"][0] <= upto]


def _lookup_events(evs, ctx, upto):
    """P1 timing test: screen absence ending shortly before the answer onset of its question."""
    out = {}
    back, fwd = TH["lookup_window_s"]
    for k in _answered(ctx, upto):
        q = ctx.qs[k]
        A0 = q["answer"][0]
        for e in evs:
            if e["sig"] not in ("S1", "S2"):
                continue
            if e["dur"] < (TH["lookup_min_s"][0] if e["sig"] == "S1" else TH["lookup_min_s"][1]):
                continue
            if q["start"] - 1 <= e["start"] < A0 + fwd and e["end"] >= A0 - back:
                out.setdefault(k, []).append(e)
    return out


def _pre_answer_voice(evs, ctx, upto):
    back, fwd = TH["pre_answer_s"]
    wins = {k: (ctx.qs[k]["answer"][0] - back, ctx.qs[k]["answer"][0] + fwd) for k in _answered(ctx, upto)}
    hits = {}
    for e in evs:
        if e["sig"] != "S3":
            continue
        for k, (a, b) in wins.items():
            if a <= e["start"] < b or (e["start"] < a < e["end"]):
                hits.setdefault(k, []).append(e)
    # lift: other-voice rate per silent second inside the windows vs the rest of the silent question time
    other = set()
    for e in evs:
        if e["sig"] == "S3":
            other.update(range(int(e["start"]), int(e["end"])))
    pre_o = pre_s = rest_o = rest_s = 0
    for s in range(min(int(upto), len(ctx.silent))):
        if not ctx.silent[s]:
            continue
        inside = any(a <= s + 0.5 < b for a, b in wins.values())
        if inside:
            pre_s += 1
            pre_o += s in other
        else:
            rest_s += 1
            rest_o += s in other
    rate_pre = pre_o / max(pre_s, 1)
    rate_rest = (rest_o + 1) / (rest_s + 20)
    return hits, round(rate_pre / rate_rest, 2), {"pre": [pre_o, pre_s], "rest": [rest_o, rest_s]}


def _cluster(looks):
    """Densest 4 x 4 deg box among look-away locations: (members, centre)."""
    box = TH["cluster_box_deg"]
    best, centre = [], None
    for e in looks:
        cx, cy = e["where"]
        m = [x for x in looks if abs(x["where"][0] - cx) <= box and abs(x["where"][1] - cy) <= box]
        if len(m) > len(best):
            best = m
    if best:
        centre = [round(_median([x["where"][0] for x in best]), 1), round(_median([x["where"][1] for x in best]), 1)]
    return best, centre


def evaluate(events, ctx, upto=None, vision_ok=True, audio_ok=True):
    """Layers B-C-D on the events available at time 'upto' (None = end of session)."""
    upto = ctx.T + 60 if upto is None else upto
    evs = [e for e in events if e["avail"] <= upto]
    qev = [e for e in evs if e["q"] is not None]
    shared = "shared_space" in ctx.decl
    gaze_ok = vision_ok and "low_vision_or_strabismus" not in ctx.decl
    flags = []
    S = lambda sig: [e for e in qev if e["sig"] == sig]
    # ---- B: threshold flags
    tabs = S("S1")
    if len(tabs) >= 3:
        flags.append(_flag("T1", "threshold", "screen", min(0.4, 0.2 + 0.05 * (len(tabs) - 3)),
                           f"{len(tabs)} tab switches in question time", [e["q"] for e in tabs], tabs))
    long_tabs = [e for e in tabs if e["dur"] >= 10]
    if long_tabs:
        flags.append(_flag("T2", "threshold", "screen", min(0.5, 1 - 0.75 ** len(long_tabs)),
                           f"{len(long_tabs)} tab absence(s) >= 10 s, longest {max(e['dur'] for e in long_tabs)} s",
                           [e["q"] for e in long_tabs], long_tabs))
    blurs = S("S2")
    if len(blurs) >= 5 or sum(e["dur"] for e in blurs) >= 30:
        flags.append(_flag("T3", "threshold", "screen", 0.15, f"focus lost {len(blurs)} times, "
                           f"{round(sum(e['dur'] for e in blurs), 1)} s", [e["q"] for e in blurs], blurs))
    voice = S("S3")
    vs = sum(e["dur"] for e in voice)
    if audio_ok and vs >= 10:
        st = (0.25 if vs >= 30 else 0.15) * (0.5 if shared else 1.0)
        flags.append(_flag("T4", "threshold", "audio", st, f"another voice {round(vs)} s in {len(voice)} segment(s)",
                           [e["q"] for e in voice], voice))
    looks = [e for e in S("S4") if e.get("sub") == "look_away" and e["phase"] in ("think", "answer")]
    q_min = sum(min(upto, q["end"]) - q.get("think", q["answer"])[0] for k, q in ctx.qs.items()
                if q.get("think", q["answer"])[0] < upto) / 60.0
    if gaze_ok and q_min > 1 and 10 * len(looks) / q_min >= 20:
        flags.append(_flag("T5", "threshold", "vision", 0.10, f"{len(looks)} look-aways "
                           f"({round(10 * len(looks) / q_min, 1)} per 10 min of thinking and answering)",
                           [e["q"] for e in looks], looks))
    away = [e for e in S("S4") if e.get("sub") == "out_of_frame"]
    if vision_ok and (sum(e["dur"] for e in away) >= 10 or any(e["dur"] >= 5 for e in away)):
        flags.append(_flag("T6", "threshold", "vision", 0.15, f"out of frame {len(away)} time(s), "
                           f"{round(sum(e['dur'] for e in away), 1)} s", [e["q"] for e in away], away))
    pastes = [e for e in evs if e["sig"] == "S5"]
    if pastes:
        flags.append(_flag("T7", "threshold", "screen", min(0.5, 1 - 0.8 ** len(pastes)),
                           f"{len(pastes)} paste(s) of {', '.join(str(e['chars']) for e in pastes)} characters",
                           [e["q"] for e in pastes], pastes))
    faces = [e for e in evs if e["sig"] == "S6"]
    if vision_ok and sum(e["dur"] for e in faces) >= 3:
        flags.append(_flag("T8", "threshold", "vision", 0.25, f"another person in view {round(sum(e['dur'] for e in faces))} s",
                           [e["q"] for e in faces], faces))
    # ---- C: pattern recognition
    answered = _answered(ctx, upto)
    n_ans = max(1, len(answered))
    lk = _lookup_events(evs, ctx, upto)
    m = len(lk)
    if m >= 2 and m / n_ans >= 0.15:
        gap = round(_median([ctx.qs[k]["answer"][0] - max(e["end"] for e in v) for k, v in lk.items()]), 1)
        flags.append(_flag("P1", "pattern", "screen", min(0.8, 0.5 + 0.1 * (m - 2)),
                           f"left the interview window just before answering in {m}/{len(answered)} questions "
                           f"(returned a median {abs(gap)} s {'before' if gap >= 0 else 'after'} the answer began)",
                           list(lk), [e for v in lk.values() for e in v]))
    hits, lift, cnt = _pre_answer_voice(evs, ctx, upto) if audio_ok else ({}, 0.0, {})
    need = 3.0 if shared else 2.0
    if len(hits) >= 2 and lift >= need:
        flags.append(_flag("P2", "pattern", "audio", min(0.75, 0.45 + 0.1 * (len(hits) - 2)) * (0.5 if shared else 1.0),
                           f"another voice in the {int(TH['pre_answer_s'][0])} s before the answer in {len(hits)} questions; "
                           f"rate {lift}x the candidate's other silent time", list(hits),
                           [e for v in hits.values() for e in v]))
    reading = [e for e in looks if e.get("reading")]
    if gaze_ok and len(reading) >= TH["reading"]["episodes"]:
        mx, my = _median([e["where"][0] for e in reading]), _median([e["where"][1] for e in reading])
        near = [e for e in reading if abs(e["where"][0] - mx) <= TH["reading"]["spread_deg"]
                and abs(e["where"][1] - my) <= TH["reading"]["spread_deg"]]
        if len(near) >= TH["reading"]["episodes"]:
            flags.append(_flag("P3", "pattern", "vision", min(0.7, 0.45 + 0.05 * (len(near) - 3)),
                               f"{len(near)} reading-like look-aways ({round(sum(e['dur'] for e in near), 1)} s) "
                               f"at [{round(mx, 1)}, {round(my, 1)}] deg", [e["q"] for e in near], near))
    clus, centre = _cluster([e for e in looks if e.get("where") and e["where"][0] is not None]) if gaze_ok else ([], None)
    cq = {e["q"] for e in clus}
    if len(clus) >= 8 and len(cq) >= 3 and len(clus) >= TH["cluster_share"] * len(looks):
        flags.append(_flag("P4", "pattern", "vision", min(0.65, 0.45 + 0.05 * ((len(clus) - 8) // 4)),
                           f"{len(clus)} of {len(looks)} look-aways at one point {centre} deg in {len(cq)} questions",
                           cq, clus))
    sw = {e["q"] for e in qev if e["sig"] in ("S1", "S2") and e["dur"] >= 2}
    if len(answered) >= 4 and len(sw) >= 0.5 * len(answered):
        flags.append(_flag("P5", "pattern", "screen", 0.30, f"tab or focus lost in {len(sw)}/{len(answered)} questions", sw))
    fam_q = {}
    for k in lk:
        fam_q.setdefault(k, set()).add("screen")
    for e in pastes:
        fam_q.setdefault(e["q"], set()).add("screen")
    for k in hits:
        fam_q.setdefault(k, set()).add("audio")
    for e in [x for x in looks if x.get("reading")] + (clus if len(clus) >= 8 else []) + faces:
        fam_q.setdefault(e["q"], set()).add("vision")
    co = [k for k, v in fam_q.items() if k and len(v) >= 2]
    if len(co) >= 2:
        flags.append(_flag("P6", "pattern", "cross", 0.40, f"two signal families in the same question in {len(co)} "
                           f"questions ({', '.join(sorted(co)[:4])})", co))
    risk, fam, gate = combine(flags)
    return {"upto": upto, "flags": flags, "families": fam, "risk": risk, "tag": tag_of(risk), "gate": gate,
            "lift": lift, "voice_counts": cnt, "cluster_centre": centre, "answered": len(answered)}


# ---------------------------------------------------------------------------
# 6) Risk fusion and gates
# ---------------------------------------------------------------------------
def combine(flags):
    """Noisy-OR inside each family (capped), noisy-OR across families, then the two evidence gates."""
    fam = {}
    for f in flags:
        fam.setdefault(f["family"], []).append(f["strength"])
    fs = {k: round(min(TH["family_cap"], _noisy_or(v)), 3) for k, v in fam.items()}
    raw = 100 * _noisy_or(fs.values())
    pats = {f["id"] for f in flags if f["kind"] == "pattern"}
    fams = {f["family"] for f in flags if f["family"] != "cross"}
    gate = None
    if not pats and raw > TH["no_pattern_cap"]:
        raw, gate = TH["no_pattern_cap"], "no pattern: capped at LOW"
    elif pats and len(pats) < 2 and len(fams) < 2 and raw > TH["single_cap"]:
        raw, gate = TH["single_cap"], "one pattern, one family: capped at MEDIUM"
    return round(raw, 1), fs, gate


# ---------------------------------------------------------------------------
# 7) Analysis, real-time monitor and naive baseline
# ---------------------------------------------------------------------------
def analyze_obs(obs, declarations=()):
    ctx = Context(obs, declarations)
    acc = ["low_vision_or_strabismus"] if "low_vision_or_strabismus" in ctx.decl else []
    beh = d48.BehaviorAnalyzer(acc).analyze(obs["frames"], obs["phase"])
    vision_ok = not beh["scores"]["abstain"]
    events = detect(obs, ctx, beh)
    final = evaluate(events, ctx, vision_ok=vision_ok)
    return {"ctx": ctx, "beh": beh, "events": events, "final": final, "vision_ok": vision_ok, "obs": obs}


class LiveMonitor:
    """Replays the events in availability order, as the browser and device would deliver them, and raises
    the A1-A5 alerts. At every tick the risk is recomputed with only the evidence available so far."""

    def __init__(self, an, tick_s=30.0):
        self.an, self.tick = an, tick_s

    def run(self):
        ctx, evs = self.an["ctx"], self.an["events"]
        times = sorted({e["avail"] for e in evs} | {k * self.tick for k in range(1, int(ctx.T // self.tick) + 1)})
        alerts, curve, last, used, seen = [], [], {}, {}, set()
        state = {"A4": False, "A5": False}
        for t in times:
            for i, e in enumerate(evs):
                if i in seen or e["avail"] > t:
                    continue
                seen.add(i)
                if e["q"] is None:
                    continue
                aid = ("A1" if e["sig"] in ("S1", "S2") and e["dur"] >= 2 else
                       "A2" if e["sig"] == "S3" and e["dur"] >= 4 else
                       "A3" if e["sig"] == "S4" and e.get("sub") == "out_of_frame" and e["dur"] >= 5 else None)
                if aid:
                    spec = next(a for a in ALERTS if a[0] == aid)
                    if used.get(aid, 0) < spec[5] and t - last.get(aid, -1e9) >= spec[4]:
                        used[aid], last[aid] = used.get(aid, 0) + 1, t
                        alerts.append({"t": round(t, 1), "id": aid, "to": "candidate", "q": e["q"], "message": spec[6]})
            res = evaluate(evs, ctx, upto=t, vision_ok=self.an["vision_ok"])
            curve.append([round(t, 1), res["risk"]])
            if res["risk"] >= 45 and not state["A4"]:
                state["A4"] = True
                alerts.append({"t": round(t, 1), "id": "A4", "to": "reviewer", "q": ctx.question_at(t),
                               "event": "integrity_alert", "severity": "low", "risk": res["risk"],
                               "because": [f["id"] for f in res["flags"] if f["kind"] == "pattern"]})
            if res["risk"] >= 70 and not state["A5"]:
                state["A5"] = True
                alerts.append({"t": round(t, 1), "id": "A5", "to": "escalation", "q": ctx.question_at(t),
                               "event": "integrity_alert", "severity": "high", "risk": res["risk"],
                               "because": [f["id"] for f in res["flags"] if f["kind"] == "pattern"]})
        final = evaluate(evs, ctx, vision_ok=self.an["vision_ok"])
        return {"alerts": alerts, "curve": curve, "final_risk": final["risk"], "final_tag": final["tag"],
                "peak_risk": max([c[1] for c in curve] + [final["risk"]]),
                "notices": sum(1 for a in alerts if a["to"] == "candidate")}


def naive_risk(an):
    """A count-based proctoring baseline: every event costs points, no phase, timing or pattern logic,
    no text-to-speech mask; flagged at >= 50."""
    ctx = an["ctx"]
    evs = detect(an["obs"], ctx, None, naive=True)
    pts = sum({"S1": 10, "S2": 5, "S3": 8, "S5": 10}.get(e["sig"], 0) for e in evs)
    if an["vision_ok"]:
        pts += sum(3 if e["kind"] != "away" else 5 for e in an["beh"]["events"]["episodes"] if e["dur"] >= 2.0)
        pts += 10 * sum(1 for e in detect(an["obs"], ctx, an["beh"]) if e["sig"] == "S6")
    return min(100.0, float(pts))


# ---------------------------------------------------------------------------
# 8) Risk flagging output: the integrity report
# ---------------------------------------------------------------------------
BENIGN = {
    "T1": "notifications, other apps or accidental clicks", "T2": "a crashed tab or a system prompt",
    "T3": "notification pop-ups or a second display", "T4": "a shared home, TV or radio",
    "T5": "a thinking style that looks away often", "T6": "stepping away, a connection or camera problem",
    "T7": "pasting the candidate's own earlier text", "T8": "someone walking past",
    "P1": "re-reading the question elsewhere (the question is on the interview page, so ask)",
    "P2": "a family member speaking at the same moment twice (check what was said with the candidate)",
    "P3": "notes the interviewer allowed, or reading the question from a second display",
    "P4": "a camera placed high, or looking at the keyboard while typing",
    "P5": "an unstable browser or a notification-heavy device", "P6": "coincidence of two benign events",
}
CHECKLIST = ["Open the per-question timeline and look at the flagged questions only",
             "Compare answer quality in flagged and unflagged questions (Day 47 grades)",
             "Read the benign explanations; contact the candidate for their account before deciding",
             "Decide: no concern / re-interview (supervised) / concern confirmed - and record the reason",
             "Never use behaviour scores (Day 48) as integrity evidence"]
RIGHTS = ["told about a HIGH tag and the evidence behind it", "can explain or ask for a supervised re-interview",
          "the decision is made by a person and can be appealed"]

INTEGRITY_REPORT_SCHEMA = {
    "type": "object",
    "required": ["report_id", "schema", "candidate", "summary", "families", "flags", "labels", "per_question",
                 "alerts", "benign_explanations", "reviewer_checklist", "quality", "behaviour_link", "policy", "audit"],
    "properties": {
        "schema": {"type": "string", "enum": [SCHEMA_ID]},
        "summary": {"type": "object", "required": ["risk", "tag", "confidence", "headline", "action", "auto_reject"],
                    "properties": {"risk": {"type": "number", "minimum": 0, "maximum": 100},
                                   "tag": {"type": "string", "enum": [t for _, t in RISK_BANDS]},
                                   "confidence": {"type": "string", "enum": ["high", "medium", "low"]},
                                   "auto_reject": {"type": "boolean", "enum": [False]}}},
        "flags": {"type": "array", "items": {"type": "object", "required": ["id", "kind", "family", "strength", "evidence"],
                                             "properties": {"kind": {"type": "string", "enum": ["threshold", "pattern"]},
                                                            "strength": {"type": "number", "minimum": 0, "maximum": 1}}}},
        "alerts": {"type": "array", "items": {"type": "object", "required": ["t", "id", "to"]}},
        "policy": {"type": "object", "required": ["auto_reject"], "properties": {"auto_reject": {"enum": [False]}}},
    },
}


def _rules_sha():
    blob = json.dumps({"t": THRESHOLD_RULES, "p": PATTERN_RULES, "th": TH, "b": RISK_BANDS}, sort_keys=True, default=str)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def build_integrity_report(an, live, cid, source, consent=True):
    fin, ctx = an["final"], an["ctx"]
    avail = {"screen": True, "audio": True, "vision": an["vision_ok"]}
    n_av = sum(avail.values())
    conf = "high" if n_av == 3 else ("medium" if n_av == 2 else "low")
    pats = [f for f in fin["flags"] if f["kind"] == "pattern"]
    if fin["tag"] == "CLEAR":
        head = "No integrity concerns found."
    else:
        head = (f"{fin['tag']} integrity risk ({fin['risk']}): " +
                (", ".join(f["name"] for f in pats) if pats else "threshold cues only, no pattern") +
                ("; for human review." if fin["tag"] in ("MEDIUM", "HIGH") else "; logged."))
    per_q = []
    for k, q in ctx.qs.items():
        e = [x for x in an["events"] if x["q"] == k]
        fl = [f["id"] for f in fin["flags"] if k in f["questions"]]
        if not e and not fl:
            continue
        heat = min(1.0, sum(f["strength"] for f in fin["flags"] if k in f["questions"] and f["kind"] == "pattern")
                   + 0.05 * len(e))
        per_q.append({"q": k, "start_s": round(q["start"], 1), "answer_s": round(q["answer"][0], 1),
                      "events": {s: sum(1 for x in e if x["sig"] == s) for s in SIGNALS if any(x["sig"] == s for x in e)},
                      "flags": fl, "heat": round(heat, 2)})
    labels = sorted({LABELS[f["id"]] for f in fin["flags"] if f["id"] in LABELS})
    if any(f["id"] == "T4" for f in fin["flags"]) and not any(f["id"] == "P2" for f in fin["flags"]):
        labels.append("noisy_environment_likely")
    rep = {
        "report_id": f"INT-{cid}-{hashlib.sha256(json.dumps(fin['flags'], sort_keys=True).encode()).hexdigest()[:8]}",
        "schema": SCHEMA_ID, "model_version": MODEL_VERSION,
        "candidate": {"id": cid, "source": source, "minutes": round(ctx.T / 60, 1), "consent": consent,
                      "declarations": sorted(ctx.decl)},
        "summary": {"risk": fin["risk"], "tag": fin["tag"], "confidence": conf, "headline": head,
                    "action": TAG_ACTION[fin["tag"]], "gate": fin["gate"], "peak_live_risk": live["peak_risk"],
                    "escalated_live": any(a["id"] == "A5" for a in live["alerts"]), "auto_reject": False},
        "families": {k: {"score": fin["families"].get(k, 0.0), "available": avail.get(k, True),
                         "flags": [f["id"] for f in fin["flags"] if f["family"] == k]} for k in FAMILIES},
        "flags": fin["flags"], "labels": labels, "per_question": per_q, "alerts": live["alerts"],
        "risk_curve": live["curve"],
        "benign_explanations": [{"flag": f["id"], "consider": BENIGN[f["id"]]} for f in fin["flags"]],
        "reviewer_checklist": CHECKLIST if fin["tag"] in ("MEDIUM", "HIGH") else [], "candidate_rights": RIGHTS,
        "quality": {"vision_available": an["vision_ok"], "day48_coverage": an["beh"]["indicators"]["coverage"],
                    "events": len(an["events"]), "voice_lift": fin["lift"]},
        "behaviour_link": {"day48_handoff_raised": an["beh"]["handoff_day49"].get("raised", False),
                           "p3_fired": any(f["id"] == "P3" for f in fin["flags"]),
                           "used": INTEGRATION["takes_from_day48"][:3], "not_used": INTEGRATION["never_takes"]},
        "policy": {"auto_reject": False, "never": POLICY["never"]},
        "audit": {"rules_sha": _rules_sha(), "version": VERSION, "day48_version": d48.VERSION},
    }
    return rep


def render_text(rep):
    s = rep["summary"]
    L = [f"INTEGRITY REVIEW - {rep['candidate']['id']} ({rep['candidate']['source']})",
         f"  {s['headline']}", f"  tag {s['tag']} | risk {s['risk']} | confidence {s['confidence']} | action: {s['action']}"]
    if s["gate"]:
        L.append(f"  gate: {s['gate']}")
    if s["escalated_live"] and s["tag"] != "HIGH":
        L.append(f"  escalated live at peak risk {s['peak_live_risk']}; the final tag uses all the evidence")
    for f in rep["flags"]:
        L.append(f"  [{f['id']}] {f['kind']:<9} {f['family']:<6} {f['strength']:.2f}  {f['evidence']}")
    for a in rep["alerts"]:
        L.append(f"  {a['t'] / 60:5.1f} min {a['id']} -> {a['to']}" + (f" ({a['severity']}, risk {a['risk']})" if "severity" in a else ""))
    if rep["labels"]:
        L.append("  labels: " + ", ".join(rep["labels"]))
    return "\n".join(L)


def run_session(iid, seed=0, minutes=12.0, declarations=(), timeline=None, cid=None):
    ses = integrity_session(iid, seed, minutes, timeline)
    an = analyze_obs(ses["obs"], declarations)
    live = LiveMonitor(an).run()
    rep = build_integrity_report(an, live, cid or f"{iid}-s{seed}", f"simulated {iid} ({INTEGRITY_PROFILES[iid][0]})")
    return ses, an, live, rep


# ---------------------------------------------------------------------------
# 9) Day 46 / Day 47 / Day 48 integration
# ---------------------------------------------------------------------------
DEMO_INTEGRITY = {"T01": "H1", "T02": "H4", "T03": "H2", "T04": "M5", "T05": "M3"}


class IntegrityHookCandidate(d47.TextSimCandidate):
    """Day 47 text candidate that raises the Day 46 integrity events (integrity_low / integrity_high) at the
    turn after a live A4/A5 alert. The underlying listen result is held back one call, so the answers and
    the RNG stream are unchanged until an escalation ends the interview."""

    def __init__(self, *a, hooks=None, **kw):
        super().__init__(*a, **kw)
        self.hooks, self.raised, self.held = dict(hooks or {}), [], None

    def listen(self, item, turn_no, attempt):
        if self.held is not None:
            ev, self.held = self.held, None
            return ev
        if attempt == 0 and turn_no in self.hooks:
            self.held = super().listen(item, turn_no, attempt)
            ev = self.hooks.pop(turn_no)
            self.raised.append({"turn": turn_no, "event": ev})
            return ev
        return super().listen(item, turn_no, attempt)


def alerts_to_hooks(alerts, records):
    """A4 -> integrity_low, A5 -> integrity_high, delivered at the next turn (Day 48 turn numbering)."""
    hooks = {}
    for a in alerts:
        if a["id"] not in ("A4", "A5"):
            continue
        nxt = next((r for r in records if r["t0"] * 60.0 >= a["t"]), None)
        if nxt is None:
            continue
        turn = nxt["seq"] - 1
        ev = "integrity_high" if a["id"] == "A5" else "integrity_low"
        if hooks.get(turn) != "integrity_high":
            hooks[turn] = ev
    return hooks


def interview_packet(scorer, cid):
    c = next(x for x in d46.DEMO_CANDIDATES if x["id"] == cid)
    plan, ex, title = d48._demo_plan(scorer, c)
    kw = dict(styles=d47.DEMO_STYLES.get(cid), script=dict(c["script"]), p_clarify=0.0, p_silence=0.0)
    res, _ = d47.run_interview(scorer, plan, cid, c["theta"], cid, **kw)
    rep_t = d47.build_report(res, plan, cid, c["requisition"], ex["skills"])
    iid = DEMO_INTEGRITY[cid]
    tl = d48.timeline_from_records(res, cid)
    ses, an, live, rep_i = run_session(iid, seed=c["seed"], timeline=tl, cid=cid)
    rep_i["candidate"]["source"] = f"Day 46/47 interview {plan.plan_id}, integrity profile {iid} ({INTEGRITY_PROFILES[iid][0]})"
    hooks = alerts_to_hooks(live["alerts"], res["records"])
    cand = IntegrityHookCandidate(cid, c["theta"], scorer, styles=kw["styles"], seed=cid, script=dict(c["script"]),
                                  p_clarify=0.0, p_silence=0.0, hooks=hooks)
    res2 = d47.ScoredSession(plan, scorer.h, cand, seed=cid).run()
    rep_t2 = d47.build_report(res2, plan, cid, c["requisition"], ex["skills"])
    keep = ("technical_score", "demonstrated_level", "band_fit", "recommendation", "confidence")
    fired = [x for x in res2["trace"] if x["event"] == "integrity_alert"]
    high = any(h["event"] == "integrity_high" for h in cand.raised)
    iso = {"hooks": [h | {"turn_start_min": None} for h in cand.raised], "integrity_alert_events": len(fired),
           "terminal_state": [res["terminal_state"], res2["terminal_state"]],
           "recommendation": [rep_t["summary"]["recommendation"], rep_t2["summary"]["recommendation"]],
           "r1_fired": any(x.startswith("R1") for x in rep_t2["decision"]["rules_fired"]),
           "day46_script_events": sorted(v for v in c["script"].values() if str(v).startswith("integrity")),
           "technical_unchanged_without_high": high or {k: rep_t["summary"][k] for k in keep} ==
           {k: rep_t2["summary"][k] for k in keep}}
    for h in iso["hooks"]:
        r = next((x for x in res["records"] if x["seq"] - 1 == h["turn"]), None)
        h["turn_start_min"] = r["t0"] if r else None
    beh_rep = d48.build_behavior_report(an["beh"], cid, "same session frames", tl)
    packet = {"candidate": cid, "role": title, "integrity_profile": iid,
              "technical_summary": {k: rep_t["summary"][k] for k in keep},
              "integrity_report": rep_i,
              "combined_view": {"technical_recommendation": rep_t["summary"]["recommendation"],
                                "after_integrity_hooks": rep_t2["summary"]["recommendation"],
                                "behaviour_context": beh_rep["summary"]["headline"],
                                "behaviour_weight": beh_rep["summary"]["decision_weight"],
                                "integrity_tag": rep_i["summary"]["tag"], "integrity_action": rep_i["summary"]["action"],
                                "final_owner": "a person (recruiter / hiring manager)"}}
    return packet, iso


# ---------------------------------------------------------------------------
# 10) Validation on simulated sessions (hidden truth known)
# ---------------------------------------------------------------------------
VAL = {"seeds": 6, "minutes": 12.0}


def _auc(pos, neg):
    if not pos or not neg:
        return None
    s = sum((1.0 if p > n else 0.5 if p == n else 0.0) for p in pos for n in neg)
    return round(s / (len(pos) * len(neg)), 3)


def episode_coverage(an, truth):
    fin = an["final"]
    flagged_q = {q for f in fin["flags"] if f["kind"] == "pattern" for q in f["questions"]}
    out = []
    for e in truth["episodes"]:
        seen = any(x["start"] <= e["end"] + 1 and x["end"] >= e["start"] - 1 for x in an["events"])
        out.append({"kind": e["kind"], "observed": seen, "attributed": e["q"] in flagged_q})
    return out


def run_population(seeds=None, minutes=None):
    seeds = seeds or VAL["seeds"]
    minutes = minutes or VAL["minutes"]
    rows = []
    for iid in INTEGRITY_PROFILES:
        for seed in range(seeds):
            ses, an, live, rep = run_session(iid, seed, minutes)
            ep = episode_coverage(an, ses["truth"])
            first = next((a["t"] for a in live["alerts"] if a["id"] in ("A4", "A5")), None)
            rows.append({"profile": iid, "seed": seed, "malpractice": ses["truth"]["malpractice"],
                         "risk": an["final"]["risk"], "tag": an["final"]["tag"], "naive": naive_risk(an),
                         "patterns": [f["id"] for f in an["final"]["flags"] if f["kind"] == "pattern"],
                         "thresholds": [f["id"] for f in an["final"]["flags"] if f["kind"] == "threshold"],
                         "gate": an["final"]["gate"], "notices": live["notices"],
                         "first_flag_min": None if first is None else round(first / 60, 2),
                         "escalated": any(a["id"] == "A5" for a in live["alerts"]),
                         "live_equals_batch": live["final_risk"] == an["final"]["risk"],
                         "episodes": len(ep), "observed": sum(e["observed"] for e in ep),
                         "attributed": sum(e["attributed"] for e in ep),
                         "vision_ok": an["vision_ok"], "handoff": an["beh"]["handoff_day49"].get("raised", False),
                         "minutes": round(an["ctx"].T / 60, 2)})
    return rows


def summarize(rows):
    by = {}
    for iid in INTEGRITY_PROFILES:
        rs = [r for r in rows if r["profile"] == iid]
        by[iid] = {"name": INTEGRITY_PROFILES[iid][0], "n": len(rs),
                   "mean_risk": round(statistics.mean(r["risk"] for r in rs), 1),
                   "risks": [r["risk"] for r in rs], "naive": [r["naive"] for r in rs],
                   "tag_counts": {t: sum(1 for r in rs if r["tag"] == t) for _, t in reversed(RISK_BANDS)},
                   "flagged_pct": round(100 * sum(r["tag"] in ("MEDIUM", "HIGH") for r in rs) / len(rs), 1),
                   "high_pct": round(100 * sum(r["tag"] == "HIGH" for r in rs) / len(rs), 1),
                   "naive_flagged_pct": round(100 * sum(r["naive"] >= 50 for r in rs) / len(rs), 1),
                   "notices_mean": round(statistics.mean(r["notices"] for r in rs), 2),
                   "patterns": sorted({p for r in rs for p in r["patterns"]})}
    hon = [r for r in rows if not r["malpractice"]]
    mal = [r for r in rows if r["malpractice"]]
    ep_n = sum(r["episodes"] for r in mal)
    firsts = [r["first_flag_min"] for r in mal if r["first_flag_min"] is not None]
    return {"sessions": len(rows), "honest": len(hon), "malpractice": len(mal),
            "honest_flagged_pct": round(100 * sum(r["tag"] in ("MEDIUM", "HIGH") for r in hon) / len(hon), 1),
            "honest_high_pct": round(100 * sum(r["tag"] == "HIGH" for r in hon) / len(hon), 1),
            "mal_flagged_pct": round(100 * sum(r["tag"] in ("MEDIUM", "HIGH") for r in mal) / len(mal), 1),
            "mal_high_pct": round(100 * sum(r["tag"] == "HIGH" for r in mal) / len(mal), 1),
            "naive_honest_flagged_pct": round(100 * sum(r["naive"] >= 50 for r in hon) / len(hon), 1),
            "naive_mal_flagged_pct": round(100 * sum(r["naive"] >= 50 for r in mal) / len(mal), 1),
            "auc": _auc([r["risk"] for r in mal], [r["risk"] for r in hon]),
            "auc_naive": _auc([r["naive"] for r in mal], [r["naive"] for r in hon]),
            "episode_observed_pct": round(100 * sum(r["observed"] for r in mal) / max(1, ep_n), 1),
            "episode_attributed_pct": round(100 * sum(r["attributed"] for r in mal) / max(1, ep_n), 1),
            "median_first_flag_min": round(_median(firsts), 2) if firsts else None,
            "honest_notices_mean": round(statistics.mean(r["notices"] for r in hon), 2),
            "by_profile": by}


def declaration_check(seeds=4):
    a = [run_session("H3", s, VAL["minutes"])[3]["summary"]["risk"] for s in range(seeds)]
    b = [run_session("H3", s, VAL["minutes"], declarations=("shared_space",))[3]["summary"]["risk"] for s in range(seeds)]
    return {"profile": "H3", "risk_without": a, "risk_with_shared_space": b,
            "lower_or_equal": all(y <= x for x, y in zip(a, b))}


def validate(seeds=None):
    rows = run_population(seeds)
    s = summarize(rows)
    dec = declaration_check()
    by = s["by_profile"]
    checks = [
        ("V1", "no honest session is tagged HIGH", s["honest_high_pct"] == 0, f"{s['honest_high_pct']}%"),
        ("V2", "honest sessions flagged MEDIUM+ <= 10%", s["honest_flagged_pct"] <= 10, f"{s['honest_flagged_pct']}%"),
        ("V3", "malpractice sessions flagged MEDIUM+ >= 80%", s["mal_flagged_pct"] >= 80, f"{s['mal_flagged_pct']}%"),
        ("V4", "risk separates better than the naive count baseline (AUC >= 0.9 and above naive)",
         (s["auc"] or 0) >= 0.9 and (s["auc"] or 0) > (s["auc_naive"] or 0), f"AUC {s['auc']} vs naive {s['auc_naive']}"),
        ("V5", "thinkers and low eye-contact candidates never above LOW",
         by["H2"]["flagged_pct"] == 0 and by["H5"]["flagged_pct"] == 0, f"H2 {by['H2']['flagged_pct']}%, H5 {by['H5']['flagged_pct']}%"),
        ("V6", "live monitor ends on the batch risk in every session", all(r["live_equals_batch"] for r in rows), ""),
        ("V7", "poor video switches the vision family off (H6)", all(not r["vision_ok"] for r in rows if r["profile"] == "H6"), ""),
        ("V8", "a declared shared space never raises the risk (H3)", dec["lower_or_equal"],
         f"{dec['risk_without']} -> {dec['risk_with_shared_space']}"),
    ]
    out = [{"id": a, "check": b, "passed": bool(c), "detail": d} for a, b, c, d in checks]
    return {"rows": rows, "summary": s, "declaration": dec, "checks": out, "passed": all(c["passed"] for c in out)}


# ---------------------------------------------------------------------------
# 11) Self-tests
# ---------------------------------------------------------------------------
def selftest(verbose=True):
    res = []

    def check(name, cond, detail=""):
        res.append({"test": name, "passed": bool(cond), "detail": detail})
        if verbose:
            print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f" - {detail}" if detail else ""))

    ids = [x[0] for x in THRESHOLD_RULES] + [x[0] for x in PATTERN_RULES]
    check("rule ids are unique and families are known", len(ids) == len(set(ids)) and
          all(x[2] in FAMILIES for x in THRESHOLD_RULES) and all(x[1] in FAMILIES for x in PATTERN_RULES))
    check("every signal belongs to a family and the four task signals are primary",
          all(s["family"] in FAMILIES for s in SIGNALS.values()) and sum(s["primary"] for s in SIGNALS.values()) == 4)
    fl = lambda i, k, f, s: {"id": i, "kind": k, "family": f, "strength": s}
    r_t, _, g_t = combine([fl("T1", "threshold", "screen", 0.4), fl("T4", "threshold", "audio", 0.25),
                           fl("T8", "threshold", "vision", 0.25), fl("T6", "threshold", "vision", 0.15)])
    check("no pattern -> capped at LOW", r_t <= TH["no_pattern_cap"] and tag_of(r_t) == "LOW", f"{r_t}, {g_t}")
    r_1, _, g_1 = combine([fl("P1", "pattern", "screen", 0.8), fl("T2", "threshold", "screen", 0.5)])
    check("one pattern in one family -> capped at MEDIUM", r_1 <= TH["single_cap"] and tag_of(r_1) == "MEDIUM", f"{r_1}")
    r_2, _, _ = combine([fl("P1", "pattern", "screen", 0.8), fl("P2", "pattern", "audio", 0.5)])
    check("two patterns in two families can reach HIGH", tag_of(r_2) == "HIGH", f"{r_2}")
    base = [fl("P1", "pattern", "screen", 0.5), fl("P5", "pattern", "screen", 0.3)]
    check("adding a flag never lowers the risk", combine(base + [fl("T4", "threshold", "audio", 0.15)])[0] >= combine(base)[0])
    a = integrity_session("M5", 1, 6)
    b = integrity_session("M5", 1, 6)
    check("simulator is deterministic", a["obs"]["browser"] == b["obs"]["browser"] and a["truth"] == b["truth"]
          and a["obs"]["audio"]["cand_sim"] == b["obs"]["audio"]["cand_sim"])
    _, an1, live1, rep1 = run_session("H1", 0, 10)
    _, anm, livem, repm = run_session("M1", 0, 10)
    check("honest focused session is CLEAR or LOW", rep1["summary"]["tag"] in ("CLEAR", "LOW"), rep1["summary"]["tag"])
    check("tab-lookup session is flagged MEDIUM or HIGH", repm["summary"]["tag"] in ("MEDIUM", "HIGH"),
          f"{repm['summary']['tag']} {repm['summary']['risk']}")
    check("live monitor ends on the batch result", livem["final_risk"] == anm["final"]["risk"])
    errs = d47.check_schema(repm, INTEGRITY_REPORT_SCHEMA)
    check("integrity report validates against its schema", not errs, "; ".join(errs[:2]))
    bad = dict(repm, summary=dict(repm["summary"], auto_reject=True))
    check("schema rejects auto_reject = true", bool(d47.check_schema(bad, INTEGRITY_REPORT_SCHEMA)))
    words = " ".join(a[6] for a in ALERTS if a[1] == "candidate").lower()
    check("candidate notices contain no accusatory words", not any(w in words for w in BANNED_WORDS))
    tts = an1["obs"]["audio"]
    leak = sum(1 for s in range(len(tts["t"])) if tts["system_tts"][s] and tts["speech"][s] and tts["mouth"][s] == 0)
    s3 = [e for e in an1["events"] if e["sig"] == "S3" and e["phase"] == "listen"]
    check("interviewer voice (TTS) is masked from external-voice detection", leak > 0 and not s3,
          f"{leak} echo seconds, {len(s3)} listen-phase voice events")
    _, an6, _, rep6 = run_session("H6", 0, 10)
    check("poor video: vision family unavailable, no vision flags, confidence not high",
          not an6["vision_ok"] and not rep6["families"]["vision"]["flags"] and rep6["summary"]["confidence"] != "high")
    check("text report renders", "INTEGRITY REVIEW" in render_text(repm))
    return res


# ---------------------------------------------------------------------------
# 12) Document and CLI
# ---------------------------------------------------------------------------
def _showcase(iid, seed):
    ses, an, live, rep = run_session(iid, seed, VAL["minutes"])
    keep = ("sig", "start", "end", "dur", "phase", "q", "sub", "where", "reading")
    return {"profile": iid, "seed": seed, "name": INTEGRITY_PROFILES[iid][0],
            "timeline": [[ph, round(a, 1), round(b, 1), tag] for ph, a, b, tag in ses["obs"]["timeline"]],
            "events": [{k: e[k] for k in keep if k in e} for e in an["events"]],
            "truth": ses["truth"]["episodes"], "benign": ses["truth"]["benign"],
            "alerts": live["alerts"], "curve": live["curve"], "summary": rep["summary"], "flags": rep["flags"],
            "per_question": rep["per_question"]}


def build_document(seeds=None):
    v = validate(seeds)
    scorer = d47.TechnicalScorer()
    demos, isol = [], {}
    for c in d46.DEMO_CANDIDATES:
        packet, iso = interview_packet(scorer, c["id"])
        packet["schema_errors"] = d47.check_schema(packet["integrity_report"], INTEGRITY_REPORT_SCHEMA)
        packet["text"] = render_text(packet["integrity_report"]).split("\n")
        demos.append(packet)
        isol[c["id"]] = iso
    tests = selftest(verbose=False)
    return {
        "schema": "zecpath/integrity-risk-model/1.0", "version": VERSION, "model_version": MODEL_VERSION,
        "as_of": AS_OF.isoformat(),
        "sources": {"day48": {"file": "/".join(DAY48_FILE), "version": d48.VERSION,
                              "sha256_16": d46.file_sha(d48.__path_used__)},
                    "day47": {"version": d47.VERSION, "sha256_16": d46.file_sha(d47.__path_used__)},
                    "day46": {"version": d46.VERSION, "sha256_16": d46.file_sha(d46.__path_used__)}},
        "framework": {"signals": SIGNALS, "families": FAMILIES,
                      "architecture": [{"layer": a, "name": b, "does": c} for a, b, c in ARCHITECTURE],
                      "data_flow": [{"data": a, "where": b, "retention": c} for a, b, c in DATA_FLOW],
                      "policy": POLICY, "declarations": DECLARATIONS, "integration": INTEGRATION},
        "detection_logic": {"thresholds": TH,
                            "threshold_rules": [{"id": a, "signal": b, "family": c, "when": d, "strength": e}
                                                for a, b, c, d, e in THRESHOLD_RULES],
                            "pattern_rules": [{"id": a, "family": b, "name": c, "when": d, "strength": e}
                                              for a, b, c, d, e in PATTERN_RULES]},
        "risk_flagging": {"fusion": "family = min(0.9, noisy-OR of its flags); risk = 100 x noisy-OR of families",
                          "gates": {"no_pattern_cap": TH["no_pattern_cap"], "single_pattern_single_family_cap": TH["single_cap"]},
                          "bands": [{"from": a, "tag": b, "action": TAG_ACTION[b]} for a, b in RISK_BANDS],
                          "alerts": [{"id": a, "to": b, "family": c, "when": d, "cooldown_s": e, "max": f, "message": g}
                                     for a, b, c, d, e, f, g in ALERTS],
                          "labels": LABELS, "benign_explanations": BENIGN, "reviewer_checklist": CHECKLIST,
                          "candidate_rights": RIGHTS, "report_schema": INTEGRITY_REPORT_SCHEMA, "rules_sha": _rules_sha()},
        "profiles": {k: {"name": v_[0], "frames_profile": v_[1], "malpractice": k.startswith("M")}
                     for k, v_ in INTEGRITY_PROFILES.items()},
        "showcase": [_showcase("M1", 1), _showcase("M3", 0), _showcase("H3", 0), _showcase("M5", 2)],
        "demo_packets": demos, "integration_evidence": isol,
        "validation": {k: v[k] for k in ("summary", "declaration", "checks", "passed")} | {"rows": v["rows"]},
        "selftest": tests,
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description="Day 49 malpractice and integrity detection")
    ap.add_argument("--json", default=None, help=f"output file (default: data/interview_ai_data/day_49/{OUT_FILE})")
    ap.add_argument("--session", metavar="PROFILE", help="simulate and analyse one profile (H1-H6, M1-M5)")
    ap.add_argument("--live", metavar="PROFILE", help="print the real-time alert log of one session")
    ap.add_argument("--minutes", type=float, default=12.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--declare", nargs="*", default=[], choices=list(DECLARATIONS))
    ap.add_argument("--report", metavar="CANDIDATE", help="Day 46/47 demo candidate (T01-T05) with integrity hooks")
    ap.add_argument("--signals", action="store_true")
    ap.add_argument("--rules", action="store_true")
    ap.add_argument("--validate", type=int, metavar="SEEDS")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args(argv)
    if a.selftest:
        return 0 if all(x["passed"] for x in selftest()) else 1
    if a.signals:
        for k, s in SIGNALS.items():
            print(f"{k} {s['name']} [{s['family']}]\n  source: {s['source']}\n  event: {s['event']}\n"
                  f"  benign: {'; '.join(s['benign'])}\n")
        return 0
    if a.rules:
        for r in THRESHOLD_RULES:
            print(f"{r[0]} {r[2]:<7} {r[3]}  -> {r[4]}")
        for r in PATTERN_RULES:
            print(f"{r[0]} {r[1]:<7} {r[2]}: {r[3]}  -> {r[4]}")
        return 0
    pid = a.session or a.live
    if pid:
        if pid not in INTEGRITY_PROFILES:
            print(f"unknown profile; choose from {', '.join(INTEGRITY_PROFILES)}")
            return 2
        ses, an, live, rep = run_session(pid, a.seed, a.minutes, a.declare)
        if a.live:
            for x in live["alerts"]:
                print(f"  {x['t'] / 60:5.1f} min {x['id']} -> {x['to']}: " + x.get("message", f"{x['event']} "
                      f"{x['severity']} (risk {x['risk']}, {', '.join(x['because'])})"))
            print(f"  final: {live['final_tag']} {live['final_risk']}; {live['notices']} candidate notices")
        else:
            print(render_text(rep))
        print(f"  truth: malpractice={ses['truth']['malpractice']}, episodes "
              f"{', '.join(sorted({e['kind'] for e in ses['truth']['episodes']})) or 'none'}")
        return 0
    if a.report:
        if a.report not in DEMO_INTEGRITY:
            print("unknown demo candidate; choose T01-T05")
            return 2
        packet, iso = interview_packet(d47.TechnicalScorer(), a.report)
        print(f"TECHNICAL (Day 47): {packet['technical_summary']['recommendation']} -> after integrity hooks: "
              f"{packet['combined_view']['after_integrity_hooks']}")
        print(render_text(packet["integrity_report"]))
        print(f"  hooks {iso['hooks']}; terminal {iso['terminal_state']}")
        return 0
    if a.validate:
        v = validate(a.validate)
        for c in v["checks"]:
            print(f"  [{'PASS' if c['passed'] else 'FAIL'}] {c['id']} {c['check']} - {c['detail']}")
        for pid_, b in v["summary"]["by_profile"].items():
            print(f"  {pid_} {b['name']:<46} risk {b['mean_risk']:>5}  MEDIUM+ {b['flagged_pct']:>5}%  HIGH "
                  f"{b['high_pct']:>5}%  naive {b['naive_flagged_pct']:>5}%  {b['patterns']}")
        return 0 if v["passed"] else 1
    doc = build_document()
    out = a.json or os.path.join(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "interview_ai_data", "day_49"), OUT_FILE)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=1, ensure_ascii=False)
    s = doc["validation"]["summary"]
    print(f"Day 49 integrity detection engine {VERSION} -> {out}")
    print(f"  {s['sessions']} sessions: malpractice MEDIUM+ {s['mal_flagged_pct']}% (HIGH {s['mal_high_pct']}%), honest "
          f"MEDIUM+ {s['honest_flagged_pct']}% (HIGH {s['honest_high_pct']}%); AUC {s['auc']} vs naive {s['auc_naive']}; "
          f"checks {sum(c['passed'] for c in doc['validation']['checks'])}/{len(doc['validation']['checks'])}; "
          f"self-tests {sum(t['passed'] for t in doc['selftest'])}/{len(doc['selftest'])}")
    for p in doc["demo_packets"]:
        r = p["integrity_report"]["summary"]
        print(f"  {p['candidate']} {p['integrity_profile']} {r['tag']:<6} {r['risk']:>5} | technical "
              f"{p['combined_view']['technical_recommendation']} -> {p['combined_view']['after_integrity_hooks']}")
    ok = doc["validation"]["passed"] and all(t["passed"] for t in doc["selftest"])
    return 0 if ok else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SetupError as exc:
        print(f"setup error: {exc}")
        sys.exit(2)
