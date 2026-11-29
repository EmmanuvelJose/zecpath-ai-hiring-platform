"""
Day 31 - Edge Case & Failure Handling  (Zecpath AI Interview Platform)
======================================================================

Single-file reference implementation of:

  1. Robust AI flow logic      -> detectors + DecisionEngine + InterviewFlowController
  2. Error-handling framework  -> exception hierarchy, RetryPolicy, CircuitBreaker,
                                  FallbackChain / resilient_call
  3. Edge-case documentation   -> EDGE_CASE_CATALOG + self-test scenarios that
                                  generate edge_case_test_report.json

Handled edge cases: poor audio, language mixing, missing answers, background noise
(plus service outages, timeouts and candidate-side safety fallbacks).

Usage
-----
    python edge_case_failure_handling.py                     # run self-tests, write JSON report
    python edge_case_failure_handling.py --figures figs/     # also render the diagrams (needs matplotlib)

Only the standard library is required for the framework itself.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
from dataclasses import dataclass, field, asdict
from enum import Enum
from pathlib import Path
import threading
from typing import Callable, Dict, List, Optional, Sequence, Tuple

# ----------------------------------------------------------------------------
# 1. CONFIGURATION
# ----------------------------------------------------------------------------

CONFIG = {
    "audio": {
        "asr_conf_poor": 0.50,        # below -> transcript unreliable
        "asr_conf_marginal": 0.70,    # below -> accept but flag low confidence
        "snr_poor_db": 10.0,          # below -> speech masked by noise
        "snr_marginal_db": 15.0,      # below -> denoise + flag
        "clipping_max": 0.05,         # fraction of clipped samples
        "min_speech_ratio": 0.10,     # below -> effectively silent
    },
    "answer": {
        "min_words": 3,
        "min_duration_s": 1.5,
        "silence_timeout_s": 8.0,
        "off_topic_min_hits": 1,      # shared question/keyword stems needed to count as on-topic
    },
    "language": {
        "mix_threshold": 0.20,        # secondary-language token share => "mixed"
        "supported": ["en", "hi", "ta", "te", "ml", "kn", "bn"],
    },
    "flow": {
        "max_retries_per_question": 2,
        "max_technical_failures_per_session": 5,
        "max_skipped_questions": 3,
    },
    "retry": {"max_attempts": 3, "base_delay_s": 0.5, "factor": 2.0,
              "max_delay_s": 8.0, "jitter": 0.2},
    "breaker": {"failure_threshold": 3, "recovery_timeout_s": 30.0},
}


# ----------------------------------------------------------------------------
# 2. DOMAIN TYPES
# ----------------------------------------------------------------------------

class EdgeCase(str, Enum):
    NONE = "none"
    POOR_AUDIO = "poor_audio"
    BACKGROUND_NOISE = "background_noise"
    LANGUAGE_MIXING = "language_mixing"
    UNSUPPORTED_LANGUAGE = "unsupported_language"
    MISSING_ANSWER = "missing_answer"          # empty / silent
    INCOMPLETE_ANSWER = "incomplete_answer"    # too short / cut off / filler
    DECLINED_ANSWER = "declined_answer"        # "I don't know", "skip"
    OFF_TOPIC = "off_topic"


class Action(str, Enum):
    PROCEED = "proceed"
    PROCEED_FLAGGED = "proceed_flagged"        # accept, lower confidence, human-review flag
    RETRY = "retry"                            # ask to repeat
    CLARIFY = "clarify"                        # rephrase / give hint / ask preference
    SWITCH_TO_TEXT = "switch_to_text"          # channel fallback
    SKIP_NOT_ASSESSED = "skip_not_assessed"    # move on, never penalise
    ESCALATE_HUMAN = "escalate_human"
    END_GRACEFULLY = "end_gracefully"


class AnswerStatus(str, Enum):
    ANSWERED = "answered"
    ANSWERED_LOW_CONFIDENCE = "answered_low_confidence"
    NOT_ASSESSED_TECHNICAL = "not_assessed_technical"        # our fault -> no penalty
    NOT_ASSESSED_CANDIDATE = "not_assessed_candidate"        # candidate skipped/declined


@dataclass
class Turn:
    """One candidate response as delivered by the audio + ASR layer."""
    transcript: str = ""
    asr_confidence: float = 1.0
    snr_db: float = 30.0
    duration_s: float = 5.0
    speech_ratio: float = 0.8
    clipping: float = 0.0
    silence_s: float = 0.0


@dataclass
class Question:
    qid: str
    text: str
    expected_keywords: Tuple[str, ...] = ()


@dataclass
class Detection:
    case: EdgeCase
    severity: float                 # 0 (harmless) .. 1 (blocking)
    evidence: Dict[str, object] = field(default_factory=dict)


@dataclass
class Decision:
    action: Action
    case: EdgeCase
    reason: str
    message: str = ""
    flags: List[str] = field(default_factory=list)
    confidence_penalty: float = 0.0
    attempt: int = 0
    status: Optional[AnswerStatus] = None


# ----------------------------------------------------------------------------
# 3. DETECTORS
# ----------------------------------------------------------------------------

_SCRIPTS = {
    "hi": (0x0900, 0x097F), "bn": (0x0980, 0x09FF), "ta": (0x0B80, 0x0BFF),
    "te": (0x0C00, 0x0C7F), "kn": (0x0C80, 0x0CFF), "ml": (0x0D00, 0x0D7F),
    "ar": (0x0600, 0x06FF), "zh": (0x4E00, 0x9FFF),
}
# Romanised Hindi / Tamil ("Hinglish" / "Tanglish") marker words. Words that are also common
# English words ("main", "sari", "so") are deliberately left out to avoid false code-switch hits.
_ROMAN_MARKERS = {
    "hi": {"hai", "hain", "nahi", "nahin", "kya", "mein", "aur", "kaam", "accha", "acha", "haan",
           "toh", "tha", "thi", "raha", "kiya", "mera", "meri", "hum", "kar", "karta", "karti",
           "ko", "hoon", "karke", "dekhta", "dekh", "lekin", "bahut", "saal", "ka", "ki", "ke"},
    "ta": {"illa", "enna", "naan", "seiyren", "irukku", "romba", "ange", "inge", "ku", "pannuven",
           "pannren", "appuram"},
}
_FILLERS = {"um", "uh", "umm", "uhh", "hmm", "hm", "er", "ah", "like", "so", "well", "okay", "ok"}
# "I don't know"-style phrases are unambiguous; "pass" / "skip" are also ordinary technical words
# ("pass the parameter", "skip the cache"), so they only count when the whole reply is a skip request.
_STRONG_DECLINE = re.compile(r"\b(i\s*do\s*not\s*know|i\s*don['\u2019]?t\s*know|no\s*idea|not\s*sure|"
                             r"can['\u2019]?t\s*answer|cannot\s*answer|pata\s*nahi|theriyadhu)\b", re.I)
_WEAK_DECLINE = re.compile(r"\b(pass|skip|next\s*question)\b", re.I)
_SKIP_CONTEXT = {"please", "this", "that", "one", "it", "question", "next", "the", "a", "my", "for", "now",
                 "let's", "lets", "let", "us", "i", "we", "can", "will", "would", "want", "like", "to",
                 "go", "move", "on", "and", "just", "no", "ok", "okay", "yes", "thanks", "sorry",
                 "pass", "skip"}
_STOP = set("a an the is are was were be to of in on for with and or your you what how why when where which "
            "do does did tell me about please can could would that this it explain describe give example "
            "walk through".split())
_SEPARATORS = re.compile(r"[\s.,;:!?\"\u201c\u201d()\[\]{}<>/\\|\u2026\u2013\u2014\u0964\u0965*_=+-]+")


def _script_of(ch: str) -> Optional[str]:
    """Script label of one character: a language code, "en" for Latin, "other" for any other alphabet."""
    cp = ord(ch)
    for lang, (lo, hi) in _SCRIPTS.items():
        if lo <= cp <= hi:
            return lang
    if ch.isalpha():
        return "en" if cp < 0x250 else "other"
    return None


def _tokens(text: str) -> List[str]:
    """Whitespace/punctuation tokeniser (a \\w-based regex would split Indic words at their vowel signs)."""
    out = []
    for raw in _SEPARATORS.split(text.lower()):
        tok = raw.strip("'\u2019\u2018`")
        if tok and any(ch.isalpha() for ch in tok):
            out.append(tok)
    return out


def _token_lang(tok: str) -> str:
    for ch in tok:
        if ch.isalpha():
            lang = _script_of(ch) or "en"
            break
    else:
        return "en"
    if lang == "en":                                   # Latin script -> check romanised markers
        for rl, markers in _ROMAN_MARKERS.items():
            if tok in markers:
                return rl
    return lang


def _stem(word: str) -> str:
    return word[:5]


class AudioQualityDetector:
    """Detects poor audio and background noise from ASR + signal metrics."""

    def detect(self, t: Turn) -> List[Detection]:
        c = CONFIG["audio"]
        out: List[Detection] = []
        ev = {"asr_confidence": t.asr_confidence, "snr_db": t.snr_db, "clipping": t.clipping}

        # -- background noise: the signal is decodable but the environment is loud
        if t.snr_db < c["snr_poor_db"]:
            sev = min(1.0, (c["snr_poor_db"] - t.snr_db) / c["snr_poor_db"] + 0.5)
            out.append(Detection(EdgeCase.BACKGROUND_NOISE, sev, ev))
        elif t.snr_db < c["snr_marginal_db"]:
            out.append(Detection(EdgeCase.BACKGROUND_NOISE, 0.3, ev))

        # -- poor audio: low ASR confidence, clipping / distortion
        if t.asr_confidence < c["asr_conf_poor"] or t.clipping > c["clipping_max"]:
            sev = min(1.0, 1.0 - t.asr_confidence + t.clipping)
            out.append(Detection(EdgeCase.POOR_AUDIO, max(sev, 0.6), ev))
        elif t.asr_confidence < c["asr_conf_marginal"]:
            out.append(Detection(EdgeCase.POOR_AUDIO, 0.3, ev))
        return out


class LanguageMixDetector:
    """Script- and marker-based code-switch detection (Hinglish, Tanglish, ...)."""

    def profile(self, text: str) -> Dict[str, float]:
        toks = _tokens(text)
        if not toks:
            return {}
        counts: Dict[str, int] = {}
        for tok in toks:
            lang = _token_lang(tok)
            counts[lang] = counts.get(lang, 0) + 1
        total = sum(counts.values())
        return {k: round(v / total, 3) for k, v in sorted(counts.items(), key=lambda kv: -kv[1])}

    def detect(self, t: Turn) -> Optional[Detection]:
        prof = self.profile(t.transcript)
        if not prof:
            return None
        langs = list(prof)
        unsupported = [l for l in langs if l not in CONFIG["language"]["supported"] and prof[l] >= 0.3]
        if unsupported:
            return Detection(EdgeCase.UNSUPPORTED_LANGUAGE, 0.8, {"profile": prof})
        if len(langs) > 1 and prof[langs[1]] >= CONFIG["language"]["mix_threshold"]:
            return Detection(EdgeCase.LANGUAGE_MIXING, 0.3, {"profile": prof, "primary": langs[0],
                                                             "secondary": langs[1]})
        return None


class AnswerCompletenessDetector:
    """Detects missing / incomplete / declined / off-topic answers."""

    @staticmethod
    def _is_decline(text: str, toks: List[str], content: List[str]) -> bool:
        if _STRONG_DECLINE.search(text) and len(content) <= 8:
            return True
        return bool(_WEAK_DECLINE.search(text)) and all(w in _SKIP_CONTEXT for w in toks)

    def detect(self, t: Turn, q: Question, text_mode: bool = False) -> Optional[Detection]:
        """`text_mode`: the answer was typed, so speech ratio, silence and duration are meaningless."""
        c = CONFIG["answer"]
        text = t.transcript.strip()
        toks = _tokens(text)
        content = [w for w in toks if w not in _FILLERS]

        silent = (not text) or (not text_mode and (t.speech_ratio < CONFIG["audio"]["min_speech_ratio"]
                                                   or t.silence_s >= c["silence_timeout_s"]))
        if silent:
            return Detection(EdgeCase.MISSING_ANSWER, 1.0, {"silence_s": t.silence_s,
                                                            "speech_ratio": t.speech_ratio})
        if self._is_decline(text, toks, content):
            return Detection(EdgeCase.DECLINED_ANSWER, 0.7, {"text": text})
        too_short = len(content) < c["min_words"] or (not text_mode and t.duration_s < c["min_duration_s"])
        if too_short:
            return Detection(EdgeCase.INCOMPLETE_ANSWER, 0.6, {"content_words": len(content),
                                                              "duration_s": t.duration_s})
        if text.endswith(("...", ",")) or (toks and toks[-1] in {"and", "but", "because", "so", "then"}):
            return Detection(EdgeCase.INCOMPLETE_ANSWER, 0.4, {"reason": "trailing_conjunction"})
        # off-topic: a long answer sharing no term (compared by 5-letter stem) with the question or keywords
        vocab = {_stem(w) for w in _tokens(q.text) if w not in _STOP}
        vocab |= {_stem(w) for k in q.expected_keywords for w in _tokens(k)}
        if vocab and len(content) >= 8:
            hits = len(vocab & {_stem(w) for w in content})
            if hits < c["off_topic_min_hits"]:
                return Detection(EdgeCase.OFF_TOPIC, 0.5, {"shared_terms": hits})
        return None


# ----------------------------------------------------------------------------
# 4. CLARIFICATION & MESSAGE TEMPLATES (multilingual)
# ----------------------------------------------------------------------------

MESSAGES: Dict[Tuple[Action, EdgeCase], Dict[str, List[str]]] = {
    (Action.RETRY, EdgeCase.POOR_AUDIO): {
        "en": ["Sorry, I couldn't hear that clearly. Could you please repeat your answer?",
               "The audio is still unclear. Please move closer to your microphone and try once more."],
        "hi": ["क्षमा करें, आवाज़ साफ़ नहीं आई। क्या आप कृपया दोबारा बोल सकते हैं?",
               "आवाज़ अभी भी स्पष्ट नहीं है। कृपया माइक्रोफ़ोन के पास आकर फिर से बोलें।"],
        "ta": ["மன்னிக்கவும், தெளிவாகக் கேட்கவில்லை. தயவுசெய்து மீண்டும் சொல்ல முடியுமா?",
               "ஒலி இன்னும் தெளிவாக இல்லை. மைக்கிற்கு அருகில் வந்து மீண்டும் சொல்லுங்கள்."],
    },
    (Action.RETRY, EdgeCase.BACKGROUND_NOISE): {
        "en": ["There seems to be a lot of background noise. Could you move somewhere quieter and repeat that?",
               "It's still noisy on your side. Please mute other devices or use headphones, then try again."],
        "hi": ["पीछे बहुत शोर है। क्या आप शांत जगह जाकर दोबारा बोल सकते हैं?",
               "अभी भी शोर है। कृपया हेडफ़ोन लगाएँ और फिर से कोशिश करें।"],
        "ta": ["பின்னணியில் அதிக சத்தம் உள்ளது. அமைதியான இடத்தில் மீண்டும் சொல்ல முடியுமா?",
               "இன்னும் சத்தம் உள்ளது. ஹெட்ஃபோன் பயன்படுத்தி மீண்டும் முயற்சிக்கவும்."],
    },
    (Action.RETRY, EdgeCase.MISSING_ANSWER): {
        "en": ["I didn't catch a response. Are you still there? Please take your time and answer when ready.",
               "I still can't hear an answer. Would you like me to repeat the question?"],
        "hi": ["मुझे कोई उत्तर नहीं सुनाई दिया। क्या आप वहाँ हैं? तैयार होने पर उत्तर दें।",
               "अभी भी उत्तर नहीं मिला। क्या मैं प्रश्न दोहराऊँ?"],
        "ta": ["பதில் கேட்கவில்லை. நீங்கள் இருக்கிறீர்களா? தயாரானதும் பதிலளிக்கவும்.",
               "இன்னும் பதில் கேட்கவில்லை. கேள்வியை மீண்டும் சொல்லவா?"],
    },
    (Action.CLARIFY, EdgeCase.INCOMPLETE_ANSWER): {
        "en": ["Could you expand on that a little? A specific example would help.",
               "Let me rephrase: {question_short}. Even a brief outline is fine."],
        "hi": ["क्या आप थोड़ा विस्तार से बता सकते हैं? कोई उदाहरण दें।",
               "मैं दोबारा पूछता हूँ: {question_short}। संक्षेप में भी चलेगा।"],
        "ta": ["இதை கொஞ்சம் விளக்க முடியுமா? ஓர் எடுத்துக்காட்டு தரலாம்.",
               "மீண்டும் கேட்கிறேன்: {question_short}. சுருக்கமாகச் சொன்னாலும் போதும்."],
    },
    (Action.CLARIFY, EdgeCase.DECLINED_ANSWER): {
        "en": ["That's okay. Would a simpler version help: {question_short}? Or tell me the closest thing you have done.",
               "No problem - we can come back to this if you like."],
        "hi": ["कोई बात नहीं। क्या यह आसान रूप मदद करेगा: {question_short}?",
               "ठीक है, हम बाद में इस पर लौट सकते हैं।"],
        "ta": ["பரவாயில்லை. எளிய வடிவில் கேட்கவா: {question_short}?",
               "சரி, பின்னர் இதற்கு வரலாம்."],
    },
    (Action.CLARIFY, EdgeCase.OFF_TOPIC): {
        "en": ["Thanks - I want to make sure I understood. My question was: {question_short}. Could you address that?",
               "Let me be more specific: {question_short}."],
        "hi": ["धन्यवाद - मेरा प्रश्न था: {question_short}। क्या आप इस पर बता सकते हैं?",
               "मैं स्पष्ट करता हूँ: {question_short}।"],
        "ta": ["நன்றி - என் கேள்வி: {question_short}. இதற்குப் பதிலளிக்க முடியுமா?",
               "இன்னும் தெளிவாகக் கேட்கிறேன்: {question_short}."],
    },
    (Action.CLARIFY, EdgeCase.LANGUAGE_MIXING): {
        "en": ["You're welcome to mix languages. Which language would you like me to use for the rest of the interview?"],
        "hi": ["आप भाषाएँ मिलाकर बोल सकते हैं। आगे कौन-सी भाषा इस्तेमाल करूँ?"],
        "ta": ["மொழிகளைக் கலந்து பேசலாம். மீதமுள்ள நேர்காணலுக்கு எந்த மொழி வேண்டும்?"],
    },
    (Action.CLARIFY, EdgeCase.UNSUPPORTED_LANGUAGE): {
        "en": ["I can currently conduct this interview in English, Hindi, Tamil, Telugu, Malayalam, Kannada or Bengali. Which would you prefer?"],
        "hi": ["मैं अंग्रेज़ी, हिंदी, तमिल, तेलुगु, मलयालम, कन्नड़ या बंगाली में साक्षात्कार ले सकता हूँ। आप कौन-सी चुनेंगे?"],
        "ta": ["ஆங்கிலம், இந்தி, தமிழ், தெலுங்கு, மலையாளம், கன்னடம், வங்காளம் ஆகிய மொழிகளில் நேர்காணல் நடத்தலாம். எதை விரும்புகிறீர்கள்?"],
    },
    (Action.SWITCH_TO_TEXT, EdgeCase.POOR_AUDIO): {
        "en": ["Audio quality is making this hard. Would you like to type your answers instead? Your progress is saved."],
        "hi": ["आवाज़ की गुणवत्ता के कारण दिक्कत हो रही है। क्या आप उत्तर टाइप करना चाहेंगे? आपकी प्रगति सुरक्षित है।"],
        "ta": ["ஒலித் தரம் காரணமாக சிரமம். பதில்களை தட்டச்சு செய்ய விரும்புகிறீர்களா? உங்கள் முன்னேற்றம் சேமிக்கப்பட்டது."],
    },
    (Action.SKIP_NOT_ASSESSED, EdgeCase.MISSING_ANSWER): {
        "en": ["Let's move on to the next question. This one will not count against you."],
        "hi": ["चलिए अगले प्रश्न पर चलते हैं। इसका आपके मूल्यांकन पर कोई असर नहीं पड़ेगा।"],
        "ta": ["அடுத்த கேள்விக்குச் செல்வோம். இது உங்கள் மதிப்பீட்டைப் பாதிக்காது."],
    },
    (Action.ESCALATE_HUMAN, EdgeCase.POOR_AUDIO): {
        "en": ["I'm sorry about the technical difficulties. A recruiter will contact you to reschedule or continue manually."],
        "hi": ["तकनीकी परेशानी के लिए क्षमा करें। एक रिक्रूटर आपसे संपर्क करके आगे की व्यवस्था करेगा।"],
        "ta": ["தொழில்நுட்பச் சிக்கலுக்கு வருந்துகிறோம். ஒரு ரெக்ரூட்டர் உங்களைத் தொடர்பு கொள்வார்."],
    },
    (Action.SKIP_NOT_ASSESSED, EdgeCase.DECLINED_ANSWER): {
        "en": ["No problem - we can leave that one. Let's move on; it will not count against you."],
        "hi": ["कोई बात नहीं, इसे छोड़ देते हैं। अगले प्रश्न पर चलते हैं; इसका आपके मूल्यांकन पर कोई असर नहीं पड़ेगा।"],
        "ta": ["பரவாயில்லை, இதை விட்டுவிடலாம். அடுத்த கேள்விக்குச் செல்வோம்; இது உங்கள் மதிப்பீட்டைப் பாதிக்காது."],
    },
    (Action.END_GRACEFULLY, EdgeCase.NONE): {
        "en": ["Thank you for your time. Your responses so far are saved and the team will follow up shortly."],
        "hi": ["आपके समय के लिए धन्यवाद। आपके उत्तर सुरक्षित हैं और टीम जल्द संपर्क करेगी।"],
        "ta": ["உங்கள் நேரத்திற்கு நன்றி. உங்கள் பதில்கள் சேமிக்கப்பட்டுள்ளன; குழு விரைவில் தொடர்பு கொள்ளும்."],
    },
}


# Message used when an (action, case) pair has no dedicated template.
_DEFAULT_MESSAGE_CASE = {
    Action.RETRY: EdgeCase.POOR_AUDIO, Action.CLARIFY: EdgeCase.INCOMPLETE_ANSWER,
    Action.SWITCH_TO_TEXT: EdgeCase.POOR_AUDIO, Action.SKIP_NOT_ASSESSED: EdgeCase.MISSING_ANSWER,
    Action.ESCALATE_HUMAN: EdgeCase.POOR_AUDIO, Action.END_GRACEFULLY: EdgeCase.NONE,
}


class ClarificationEngine:
    """Picks an escalating, language-matched message: attempt 1 is gentle, attempt 2 is more specific."""

    def message(self, action: Action, case: EdgeCase, attempt: int, lang: str, q: Question) -> str:
        table = MESSAGES.get((action, case))
        if table is None:
            table = MESSAGES.get((action, _DEFAULT_MESSAGE_CASE.get(action, EdgeCase.NONE)), {})
        variants = table.get(lang) or table.get("en") or [""]
        text = variants[min(max(attempt - 1, 0), len(variants) - 1)]
        short = q.text if len(q.text) <= 90 else q.text[:87] + "..."
        return text.format(question_short=short)


# ----------------------------------------------------------------------------
# 5. DECISION ENGINE  (the robust flow logic)
# ----------------------------------------------------------------------------

_MESSAGE_ACTIONS = (Action.RETRY, Action.CLARIFY, Action.SWITCH_TO_TEXT, Action.SKIP_NOT_ASSESSED,
                    Action.ESCALATE_HUMAN, Action.END_GRACEFULLY)
_AUDIO_CASES = (EdgeCase.POOR_AUDIO, EdgeCase.BACKGROUND_NOISE)


class DecisionEngine:
    """
    Pure function of (turn, question, attempt, session_state) -> Decision.
    Priority order (first match wins):
        1. missing answer / silence
        2. background noise or poor audio that blocks transcription
        3. unsupported language
        4. declined / incomplete / off-topic content
        5. accepted-with-flags (marginal audio, language mixing)
        6. clean proceed
    Session guard: once the technical-failure budget is spent, any further audio problem
    escalates to a human instead of asking the candidate to retry again.
    """

    def __init__(self) -> None:
        self.audio = AudioQualityDetector()
        self.lang = LanguageMixDetector()
        self.answer = AnswerCompletenessDetector()
        self.clarifier = ClarificationEngine()

    def _mk(self, action: Action, case: EdgeCase, reason: str, attempt: int, lang: str, q: Question,
            flags: Optional[List[str]] = None, penalty: float = 0.0,
            status: Optional[AnswerStatus] = None) -> Decision:
        msg = self.clarifier.message(action, case, attempt + 1, lang, q) if action in _MESSAGE_ACTIONS else ""
        return Decision(action, case, reason, msg, list(flags or []), penalty, attempt, status)

    def decide(self, turn: Turn, q: Question, attempt: int, lang: str = "en",
               technical_failures: int = 0, text_mode: bool = False) -> Decision:
        d = self._decide(turn, q, attempt, lang, text_mode)
        if (technical_failures >= CONFIG["flow"]["max_technical_failures_per_session"]
                and d.action in (Action.RETRY, Action.CLARIFY, Action.SWITCH_TO_TEXT)
                and d.case in _AUDIO_CASES):
            return self._mk(Action.ESCALATE_HUMAN, d.case, "technical failure budget exhausted", attempt, lang, q,
                            ["human_review", "technical_failure"], status=AnswerStatus.NOT_ASSESSED_TECHNICAL)
        return d

    def _decide(self, turn: Turn, q: Question, attempt: int, lang: str, text_mode: bool) -> Decision:
        max_r = CONFIG["flow"]["max_retries_per_question"]
        audio_dets = [] if text_mode else self.audio.detect(turn)
        worst_audio = max(audio_dets, key=lambda d: d.severity, default=None)
        blocking_audio = worst_audio is not None and worst_audio.severity >= 0.5
        content = self.answer.detect(turn, q, text_mode)
        mix = self.lang.detect(turn)

        def mk(action, case, reason, flags=None, penalty=0.0, status=None):
            return self._mk(action, case, reason, attempt, lang, q, flags, penalty, status)

        # 1. missing answer -------------------------------------------------
        if content and content.case == EdgeCase.MISSING_ANSWER:
            if attempt < max_r:
                return mk(Action.RETRY, EdgeCase.MISSING_ANSWER, "no speech detected")
            return mk(Action.SKIP_NOT_ASSESSED, EdgeCase.MISSING_ANSWER, "no answer after retries",
                      ["not_assessed"], status=AnswerStatus.NOT_ASSESSED_CANDIDATE)

        # 2. blocking audio (noise / poor quality) ---------------------------
        if blocking_audio:
            case = worst_audio.case
            if attempt < max_r - 1:
                return mk(Action.RETRY, case, f"{case.value} severity {worst_audio.severity:.2f}")
            if attempt == max_r - 1 and not text_mode:
                return mk(Action.SWITCH_TO_TEXT, case, "retries exhausted -> offer text channel",
                          ["channel_fallback"])
            return mk(Action.ESCALATE_HUMAN, case, "audio unusable in both channels",
                      ["human_review", "technical_failure"], status=AnswerStatus.NOT_ASSESSED_TECHNICAL)

        # 3. unsupported language -------------------------------------------
        if mix and mix.case == EdgeCase.UNSUPPORTED_LANGUAGE:
            if attempt < max_r:
                return mk(Action.CLARIFY, EdgeCase.UNSUPPORTED_LANGUAGE, "language outside supported set")
            return mk(Action.ESCALATE_HUMAN, EdgeCase.UNSUPPORTED_LANGUAGE, "language unresolved",
                      ["human_review"], status=AnswerStatus.NOT_ASSESSED_TECHNICAL)

        # 4. content problems -----------------------------------------------
        if content:
            # a declined answer is offered a simpler version once, then respected
            limit = 1 if content.case == EdgeCase.DECLINED_ANSWER else max_r
            if attempt < limit:
                return mk(Action.CLARIFY, content.case, f"{content.case.value}: {content.evidence}")
            if content.case == EdgeCase.INCOMPLETE_ANSWER and len(_tokens(turn.transcript)) >= 2:
                return mk(Action.PROCEED_FLAGGED, content.case, "accept partial answer after retries",
                          ["partial_answer"], 0.15, AnswerStatus.ANSWERED_LOW_CONFIDENCE)
            return mk(Action.SKIP_NOT_ASSESSED, content.case, "content still insufficient after retries",
                      ["not_assessed"], status=AnswerStatus.NOT_ASSESSED_CANDIDATE)

        # 5. acceptable but flagged -----------------------------------------
        flags: List[str] = []
        penalty, case = 0.0, EdgeCase.NONE
        if worst_audio is not None:                       # marginal noise / audio
            flags.append("denoise_applied" if worst_audio.case == EdgeCase.BACKGROUND_NOISE else "low_asr_confidence")
            penalty += 0.10
            case = worst_audio.case
        if mix and mix.case == EdgeCase.LANGUAGE_MIXING:
            flags.append("code_switching")                # normal for Indian candidates; never a penalty
            if case == EdgeCase.NONE:
                case = EdgeCase.LANGUAGE_MIXING
            if turn.asr_confidence < CONFIG["audio"]["asr_conf_marginal"] and attempt < max_r:
                return mk(Action.CLARIFY, EdgeCase.LANGUAGE_MIXING, "code-switching lowered ASR confidence")
        if worst_audio is not None:
            return mk(Action.PROCEED_FLAGGED, case, "marginal quality - accepted with lower confidence",
                      flags, penalty, AnswerStatus.ANSWERED_LOW_CONFIDENCE)
        if flags:
            return mk(Action.PROCEED_FLAGGED, case, "code-switching accepted", flags, 0.0, AnswerStatus.ANSWERED)

        # 6. clean ------------------------------------------------------------
        return mk(Action.PROCEED, EdgeCase.NONE, "clean answer", status=AnswerStatus.ANSWERED)


# ----------------------------------------------------------------------------
# 6. ERROR-HANDLING FRAMEWORK
# ----------------------------------------------------------------------------

class ErrorCode(str, Enum):
    AUDIO_UNUSABLE = "E1001"
    ASR_TIMEOUT = "E2001"
    ASR_UNAVAILABLE = "E2002"
    LLM_TIMEOUT = "E3001"
    LLM_BAD_OUTPUT = "E3002"
    TTS_FAILURE = "E4001"
    NETWORK_DROP = "E5001"
    STORAGE_FAILURE = "E6001"
    CIRCUIT_OPEN = "E9001"
    ALL_FALLBACKS_FAILED = "E9002"


class InterviewError(Exception):
    """Base class. `recoverable` drives retry vs. immediate fallback."""
    code: ErrorCode = ErrorCode.ALL_FALLBACKS_FAILED
    recoverable: bool = False

    def __init__(self, message: str = "", *, cause: Optional[BaseException] = None):
        super().__init__(message or self.__class__.__name__)
        self.cause = cause


class TransientError(InterviewError):
    recoverable = True


class ASRTimeoutError(TransientError):
    code = ErrorCode.ASR_TIMEOUT


class LLMTimeoutError(TransientError):
    code = ErrorCode.LLM_TIMEOUT


class NetworkDropError(TransientError):
    code = ErrorCode.NETWORK_DROP


class LLMBadOutputError(TransientError):       # malformed JSON, empty completion, ...
    code = ErrorCode.LLM_BAD_OUTPUT


class PermanentError(InterviewError):
    recoverable = False


class ASRUnavailableError(PermanentError):
    code = ErrorCode.ASR_UNAVAILABLE


class StorageError(PermanentError):
    code = ErrorCode.STORAGE_FAILURE


class CircuitOpenError(InterviewError):
    code = ErrorCode.CIRCUIT_OPEN
    recoverable = False


class AllFallbacksFailedError(InterviewError):
    code = ErrorCode.ALL_FALLBACKS_FAILED

    def __init__(self, message: str = "", *, traces: Optional[list] = None,
                 cause: Optional[BaseException] = None):
        super().__init__(message, cause=cause)
        self.traces = list(traces or [])


@dataclass
class RetryPolicy:
    max_attempts: int = CONFIG["retry"]["max_attempts"]
    base_delay_s: float = CONFIG["retry"]["base_delay_s"]
    factor: float = CONFIG["retry"]["factor"]
    max_delay_s: float = CONFIG["retry"]["max_delay_s"]
    jitter: float = CONFIG["retry"]["jitter"]

    def __post_init__(self) -> None:
        if self.max_attempts < 1:
            raise ValueError("max_attempts must be >= 1")

    def delay(self, attempt: int, rng: Optional[random.Random] = None) -> float:
        """Exponential backoff with +/- jitter. attempt is 1-based (delay AFTER that failed attempt)."""
        raw = min(self.max_delay_s, self.base_delay_s * self.factor ** (attempt - 1))
        r = rng or random
        return round(raw * (1 + r.uniform(-self.jitter, self.jitter)), 3)


class CircuitBreaker:
    """CLOSED -> (N failures) -> OPEN -> (timeout) -> HALF_OPEN -> success: CLOSED / failure: OPEN."""

    def __init__(self, name: str, failure_threshold: int = CONFIG["breaker"]["failure_threshold"],
                 recovery_timeout_s: float = CONFIG["breaker"]["recovery_timeout_s"],
                 clock: Callable[[], float] = time.monotonic):
        self.name, self.threshold, self.timeout, self.clock = name, failure_threshold, recovery_timeout_s, clock
        self.state, self.failures, self.opened_at = "CLOSED", 0, 0.0
        self._lock = threading.Lock()

    def allow(self) -> bool:
        with self._lock:
            if self.state == "OPEN":
                if self.clock() - self.opened_at >= self.timeout:
                    self.state = "HALF_OPEN"           # let a probe through; its outcome decides the state
                    return True
                return False
            return True

    def success(self) -> None:
        with self._lock:
            self.state, self.failures = "CLOSED", 0

    def failure(self) -> None:
        with self._lock:
            self.failures += 1
            if self.state == "HALF_OPEN" or self.failures >= self.threshold:
                self.state, self.opened_at = "OPEN", self.clock()


@dataclass
class CallTrace:
    provider: str
    attempts: int
    delays: List[float]
    outcome: str
    error: Optional[str] = None


def resilient_call(providers: Sequence[Tuple[str, Callable[[], object], CircuitBreaker]],
                   policy: Optional[RetryPolicy] = None,
                   sleep: Callable[[float], None] = time.sleep,
                   rng: Optional[random.Random] = None) -> Tuple[object, List[CallTrace]]:
    """
    Fallback chain: for each provider -> retry transient errors with backoff -> on
    permanent error / exhausted retries / open breaker, fall through to the next one.
    Raises AllFallbacksFailedError (its .traces holds the CallTrace list) when nothing works.
    """
    policy = policy or RetryPolicy()
    traces: List[CallTrace] = []
    for name, fn, breaker in providers:
        if not breaker.allow():
            traces.append(CallTrace(name, 0, [], "skipped_circuit_open"))
            continue
        delays: List[float] = []
        for attempt in range(1, policy.max_attempts + 1):
            try:
                result = fn()
                breaker.success()
                traces.append(CallTrace(name, attempt, delays, "success"))
                return result, traces
            except InterviewError as e:
                breaker.failure()
                if not e.recoverable or attempt == policy.max_attempts or not breaker.allow():
                    traces.append(CallTrace(name, attempt, delays, "failed", e.code.value))
                    break
                d = policy.delay(attempt, rng)
                delays.append(d)
                sleep(d)
            except Exception as e:                       # unknown exception -> treat as permanent, wrap
                breaker.failure()
                traces.append(CallTrace(name, attempt, delays, "failed", f"unexpected:{type(e).__name__}"))
                break
    raise AllFallbacksFailedError("all providers failed", traces=traces)


# ----------------------------------------------------------------------------
# 7. INTERVIEW FLOW CONTROLLER  (state machine + safety fallbacks)
# ----------------------------------------------------------------------------

class SessionState(str, Enum):
    ASKING = "asking"
    LISTENING = "listening"
    EVALUATING = "evaluating"
    RECOVERING = "recovering"         # retry / clarify in progress
    TEXT_MODE = "text_mode"
    ESCALATED = "escalated"
    COMPLETED = "completed"


@dataclass
class AnswerRecord:
    qid: str
    status: AnswerStatus
    transcript: str
    attempts: int
    flags: List[str]
    confidence_penalty: float


class InterviewFlowController:
    """Drives a session question-by-question and applies every safety fallback."""

    def __init__(self, questions: List[Question], lang: str = "en"):
        self.questions, self.lang = questions, lang
        self.engine = DecisionEngine()
        self.state = SessionState.ASKING
        self.records: List[AnswerRecord] = []
        self.log: List[dict] = []
        self.technical_failures = 0
        self.skipped = 0
        self.text_mode = False
        self.needs_human_review = False

    def set_language(self, lang: str) -> None:
        """Switch the interview language (e.g. after the candidate answers the language prompt)."""
        if lang not in CONFIG["language"]["supported"]:
            raise ValueError(f"unsupported language: {lang}")
        self.lang = lang

    def _log(self, qid, attempt, decision: Decision) -> None:
        self.log.append({"qid": qid, "attempt": attempt, "state": self.state.value,
                         "action": decision.action.value, "case": decision.case.value, "reason": decision.reason})

    def run_question(self, q: Question, turns: Sequence[Turn]) -> AnswerRecord:
        """`turns` = the successive candidate responses (first answer, then any re-attempts)."""
        attempt, last = 0, Turn()
        for t in turns:
            last = t
            self.state = SessionState.EVALUATING
            d = self.engine.decide(t, q, attempt, self.lang, self.technical_failures, self.text_mode)
            self._log(q.qid, attempt, d)

            if d.action in (Action.PROCEED, Action.PROCEED_FLAGGED):
                self.state = SessionState.ASKING
                rec = AnswerRecord(q.qid, d.status or AnswerStatus.ANSWERED, t.transcript, attempt + 1,
                                   d.flags, d.confidence_penalty)
                self.records.append(rec)
                return rec
            if d.action in (Action.RETRY, Action.CLARIFY):
                self.state = SessionState.RECOVERING
                if d.case in (EdgeCase.POOR_AUDIO, EdgeCase.BACKGROUND_NOISE):
                    self.technical_failures += 1
                attempt += 1
                continue
            if d.action == Action.SWITCH_TO_TEXT:
                self.state, self.text_mode = SessionState.TEXT_MODE, True
                self.technical_failures += 1
                attempt = 0                               # fresh retry budget in the new channel
                continue
            if d.action == Action.SKIP_NOT_ASSESSED:
                self.skipped += 1
                self.state = SessionState.ASKING
                rec = AnswerRecord(q.qid, d.status, t.transcript, attempt + 1, d.flags, 0.0)
                self.records.append(rec)
                return rec
            # ESCALATE_HUMAN / END_GRACEFULLY
            self.state, self.needs_human_review = SessionState.ESCALATED, True
            rec = AnswerRecord(q.qid, d.status or AnswerStatus.NOT_ASSESSED_TECHNICAL, t.transcript,
                               attempt + 1, d.flags, 0.0)
            self.records.append(rec)
            return rec

        # ran out of scripted turns without a terminal decision -> safe default (no penalty)
        rec = AnswerRecord(q.qid, AnswerStatus.NOT_ASSESSED_TECHNICAL, last.transcript, attempt,
                           ["turns_exhausted"], 0.0)
        self.records.append(rec)
        return rec

    def run(self, script: Dict[str, Sequence[Turn]]) -> Dict[str, object]:
        for q in self.questions:
            if self.state == SessionState.ESCALATED:
                break
            self.run_question(q, script.get(q.qid, [Turn(silence_s=9.0, speech_ratio=0.0)]))
            if self.skipped >= CONFIG["flow"]["max_skipped_questions"]:
                self.state, self.needs_human_review = SessionState.ESCALATED, True
                break
        if self.state != SessionState.ESCALATED:
            self.state = SessionState.COMPLETED
        return self.summary()

    def summary(self) -> Dict[str, object]:
        return {"final_state": self.state.value, "needs_human_review": self.needs_human_review,
                "text_mode": self.text_mode, "technical_failures": self.technical_failures, "skipped": self.skipped,
                "records": [asdict(r) for r in self.records]}


# ----------------------------------------------------------------------------
# 8. EDGE-CASE CATALOG  (machine-readable documentation)
# ----------------------------------------------------------------------------

EDGE_CASE_CATALOG = [
    {"id": "EC-01", "case": "poor_audio", "trigger": "asr_confidence < 0.50 or clipping > 5%",
     "detection": "AudioQualityDetector", "response": "retry -> switch_to_text -> escalate_human",
     "candidate_penalty": "none (technical, not_assessed_technical)"},
    {"id": "EC-02", "case": "background_noise", "trigger": "SNR < 10 dB (blocking) / < 15 dB (marginal)",
     "detection": "AudioQualityDetector", "response": "marginal: accept + denoise flag; blocking: retry with quiet-place hint",
     "candidate_penalty": "none; -0.10 confidence weight on marginal only"},
    {"id": "EC-03", "case": "language_mixing", "trigger": "secondary language share >= 20% of tokens",
     "detection": "LanguageMixDetector", "response": "accept with code_switching flag; clarify language only if ASR confidence drops",
     "candidate_penalty": "none"},
    {"id": "EC-04", "case": "unsupported_language", "trigger": "unsupported script share >= 30%",
     "detection": "LanguageMixDetector", "response": "offer supported languages -> escalate_human",
     "candidate_penalty": "none"},
    {"id": "EC-05", "case": "missing_answer", "trigger": "empty transcript / speech_ratio < 10% / silence >= 8 s",
     "detection": "AnswerCompletenessDetector", "response": "retry x2 -> skip as not_assessed",
     "candidate_penalty": "not scored (not_assessed_candidate)"},
    {"id": "EC-06", "case": "incomplete_answer", "trigger": "< 3 content words, < 1.5 s, or trailing conjunction",
     "detection": "AnswerCompletenessDetector", "response": "clarify x2 -> accept partial (-0.15 confidence)",
     "candidate_penalty": "confidence only"},
    {"id": "EC-07", "case": "declined_answer", "trigger": "'I don't know', 'skip', 'pass'",
     "detection": "AnswerCompletenessDetector", "response": "offer simpler version once -> skip as not_assessed",
     "candidate_penalty": "not scored"},
    {"id": "EC-08", "case": "off_topic", "trigger": ">= 8 words and no shared term with the question or its expected keywords",
     "detection": "AnswerCompletenessDetector", "response": "restate question -> skip",
     "candidate_penalty": "not scored"},
    {"id": "EC-09", "case": "asr_service_failure", "trigger": "timeout / 5xx / breaker open",
     "detection": "resilient_call", "response": "retry w/ backoff -> secondary ASR -> text mode",
     "candidate_penalty": "none"},
    {"id": "EC-10", "case": "technical_budget_exhausted", "trigger": "another audio problem after >= 5 technical failures in a session",
     "detection": "DecisionEngine", "response": "escalate_human + save state",
     "candidate_penalty": "none"},
]


# ----------------------------------------------------------------------------
# 9. SELF-TEST SCENARIOS  ->  edge_case_test_report.json
# ----------------------------------------------------------------------------

Q_PY = Question("Q1", "Explain how you would optimise a slow SQL query in production.",
                ("index", "query", "sql", "explain", "optimise"))
GOOD = "I would run EXPLAIN on the SQL query, check missing indexes and rewrite joins to reduce scans"


def _scenarios() -> List[tuple]:
    """(id, edge case, turn, attempt, expected action, extra decide() options)."""
    T = Turn
    hindi_native = "मैं SQL query को index जोड़कर और EXPLAIN plan देखकर optimise करता हूँ"
    return [
        ("S01", "baseline", T(GOOD, 0.93, 28, 12, 0.85), 0, Action.PROCEED, {}),
        ("S02", "poor_audio", T("mumble mumble", 0.31, 22, 4, 0.7), 0, Action.RETRY, {}),
        ("S03", "poor_audio", T("...", 0.30, 22, 4, 0.7), 1, Action.SWITCH_TO_TEXT, {}),
        ("S04", "poor_audio", T("...", 0.28, 22, 4, 0.7), 2, Action.ESCALATE_HUMAN, {}),
        ("S05", "poor_audio", T(GOOD, 0.62, 25, 10, 0.8), 0, Action.PROCEED_FLAGGED, {}),
        ("S06", "poor_audio", T(GOOD, 0.90, 25, 10, 0.8, clipping=0.12), 0, Action.RETRY, {}),
        ("S07", "background_noise", T(GOOD, 0.75, 6, 10, 0.8), 0, Action.RETRY, {}),
        ("S08", "background_noise", T(GOOD, 0.80, 13, 10, 0.8), 0, Action.PROCEED_FLAGGED, {}),
        ("S09", "background_noise", T(GOOD, 0.75, 5, 10, 0.8), 1, Action.SWITCH_TO_TEXT, {}),
        ("S10", "language_mixing",
         T("Main SQL query ko optimise karta hoon, index add karke aur EXPLAIN plan dekh kar", 0.88, 26, 9, 0.8),
         0, Action.PROCEED_FLAGGED, {}),
        ("S11", "language_mixing",
         T("Naan query ku index add pannuven, appuram EXPLAIN check seiyren and rewrite joins", 0.86, 26, 9, 0.8),
         0, Action.PROCEED_FLAGGED, {}),
        ("S12", "language_mixing",
         T("Main SQL query ko optimise karta hoon aur index dekhta hoon", 0.55, 26, 9, 0.8), 0, Action.CLARIFY, {}),
        ("S13", "unsupported_language",
         T("这个查询可以通过添加索引来优化并且减少全表扫描的次数", 0.80, 26, 9, 0.8), 0, Action.CLARIFY, {}),
        ("S14", "missing_answer", T("", 0.0, 26, 0, 0.0, silence_s=9.0), 0, Action.RETRY, {}),
        ("S15", "missing_answer", T("", 0.0, 26, 0, 0.0, silence_s=9.0), 2, Action.SKIP_NOT_ASSESSED, {}),
        ("S16", "incomplete_answer", T("um, uh, yes", 0.9, 26, 2.0, 0.6), 0, Action.CLARIFY, {}),
        ("S17", "incomplete_answer", T("I would add an index and then", 0.9, 26, 5.0, 0.7), 0, Action.CLARIFY, {}),
        ("S18", "incomplete_answer", T("add index", 0.9, 26, 3.0, 0.7), 2, Action.PROCEED_FLAGGED, {}),
        ("S19", "declined_answer", T("I don't know, skip this one", 0.9, 26, 3.0, 0.7), 0, Action.CLARIFY, {}),
        ("S20", "declined_answer", T("no idea, pass", 0.9, 26, 3.0, 0.7), 2, Action.SKIP_NOT_ASSESSED, {}),
        ("S21", "off_topic",
         T("Yesterday I watched a wonderful cricket match at the stadium with my whole family", 0.9, 26, 8.0, 0.8),
         0, Action.CLARIFY, {}),
        # --- regression scenarios for bugs found in review -------------------------------------
        ("S22", "language_mixing", T(hindi_native, 0.9, 25, 9, 0.8), 0, Action.PROCEED_FLAGGED, {}),
        ("S23", "declined_answer",
         T("I would pass the query parameters through a prepared statement and add an index to speed up the sql lookup",
           0.9, 26, 9.0, 0.8), 0, Action.PROCEED, {}),
        ("S24", "declined_answer", T("I don\u2019t know", 0.9, 26, 3.0, 0.7), 0, Action.CLARIFY, {}),
        ("S25", "text_mode", T(GOOD, 1.0, 40, 0.5, 0.0), 0, Action.PROCEED, {"text_mode": True}),
        ("S26", "declined_answer", T("no idea, pass", 0.9, 26, 3.0, 0.7), 1, Action.SKIP_NOT_ASSESSED, {}),
        ("S27", "technical_budget", T("...", 0.28, 22, 4, 0.7), 0, Action.ESCALATE_HUMAN, {"technical_failures": 5}),
        ("S28", "technical_budget", T(GOOD, 0.93, 28, 12, 0.85), 0, Action.PROCEED, {"technical_failures": 5}),
        ("S29", "unsupported_language",
         T("Этот запрос можно оптимизировать добавлением индекса и плана выполнения", 0.85, 26, 9, 0.8),
         0, Action.CLARIFY, {}),
    ]


def run_decision_tests() -> List[dict]:
    engine, rows = DecisionEngine(), []
    for sid, case, turn, attempt, expected, opts in _scenarios():
        d = engine.decide(turn, Q_PY, attempt, **opts)
        has_msg = bool(d.message) or d.action not in _MESSAGE_ACTIONS
        rows.append({"id": sid, "edge_case": case, "attempt": attempt, "expected": expected.value,
                     "actual": d.action.value, "detected_case": d.case.value, "flags": d.flags,
                     "confidence_penalty": d.confidence_penalty, "status": d.status.value if d.status else None,
                     "reason": d.reason, "message": d.message, "passed": d.action == expected and has_msg})
    return rows


def run_framework_tests() -> List[dict]:
    """Retry / fallback-chain / circuit-breaker behaviour with a fake clock (no real sleeping)."""
    rows, slept = [], []
    rng = random.Random(7)
    fake_sleep = slept.append

    def flaky(n_fail: int, exc=ASRTimeoutError):
        state = {"n": 0}

        def fn():
            state["n"] += 1
            if state["n"] <= n_fail:
                raise exc("simulated")
            return "transcript"
        return fn

    def always(exc):
        def fn():
            raise exc("simulated")
        return fn

    # F01 transient failures recover on the same provider
    slept.clear()
    b1 = CircuitBreaker("asr_primary")
    res, tr = resilient_call([("asr_primary", flaky(2), b1)], sleep=fake_sleep, rng=rng)
    rows.append({"id": "F01", "name": "transient x2 then success (retry+backoff)", "delays": list(slept),
                 "trace": [asdict(t) for t in tr], "passed": res == "transcript" and len(slept) == 2})

    # F02 permanent error skips retries, falls to secondary
    slept.clear()
    res, tr = resilient_call([("asr_primary", always(ASRUnavailableError), CircuitBreaker("p")),
                              ("asr_secondary", flaky(0), CircuitBreaker("s"))], sleep=fake_sleep, rng=rng)
    rows.append({"id": "F02", "name": "permanent error -> secondary ASR (no retries)", "delays": list(slept),
                 "trace": [asdict(t) for t in tr], "passed": res == "transcript" and not slept})

    # F03 everything fails -> AllFallbacksFailedError -> caller switches to text mode
    slept.clear()
    try:
        resilient_call([("asr_primary", always(ASRTimeoutError), CircuitBreaker("p")),
                        ("asr_secondary", always(NetworkDropError), CircuitBreaker("s"))],
                       sleep=fake_sleep, rng=rng)
        ok, trace = False, []
    except AllFallbacksFailedError as e:
        ok, trace = True, [asdict(t) for t in e.traces]
    rows.append({"id": "F03", "name": "all providers fail -> AllFallbacksFailedError", "delays": list(slept),
                 "trace": trace, "passed": ok})

    # F04 circuit breaker opens, skips provider, half-opens after timeout, closes on success
    now = {"t": 0.0}
    br = CircuitBreaker("asr", failure_threshold=3, recovery_timeout_s=30, clock=lambda: now["t"])
    for _ in range(3):
        br.failure()
    s1 = br.state
    blocked = not br.allow()
    now["t"] = 31
    allowed = br.allow()
    s2 = br.state
    br.success()
    rows.append({"id": "F04", "name": "circuit breaker CLOSED->OPEN->HALF_OPEN->CLOSED",
                 "states": [s1, s2, br.state], "passed": s1 == "OPEN" and blocked and allowed and
                 s2 == "HALF_OPEN" and br.state == "CLOSED"})

    # F05 backoff schedule is monotone and capped
    pol = RetryPolicy(max_attempts=6, jitter=0.0)
    sched = [pol.delay(i) for i in range(1, 7)]
    rows.append({"id": "F05", "name": "backoff schedule capped at max_delay", "delays": sched,
                 "passed": sched == [0.5, 1.0, 2.0, 4.0, 8.0, 8.0]})

    # F06 fuzz: the decision engine must never raise and must always return a well-formed Decision
    fr = random.Random(2024)
    engine = DecisionEngine()
    pool = ["", "   ", "...", "😀😀", "yes", "I don\u2019t know", "skip", GOOD, GOOD * 6, "नमस्ते मैं ठीक हूँ",
            "Main kaam karta hoon aur mujhe accha lagta hai", "这个查询可以优化", "Этот запрос", "{question_short} {0} {}",
            "add index and", "Naan romba happy, appuram enna pannuven"]
    qs = [Q_PY, Question("QX", "What is {this} {0} {} thing?", ()), Question("QY", "", ())]
    bad, checked = [], 0
    for _ in range(600):
        t = Turn(fr.choice(pool), fr.uniform(-0.2, 1.2), fr.uniform(-10, 60), fr.uniform(0, 30),
                 fr.uniform(-0.1, 1.1), fr.uniform(0, 0.3), fr.uniform(0, 20))
        try:
            d = engine.decide(t, fr.choice(qs), fr.randint(0, 5), fr.choice(["en", "hi", "ta", "xx"]),
                              fr.randint(0, 7), fr.random() < 0.3)
            ok = (isinstance(d, Decision) and isinstance(d.action, Action)
                  and (d.message or d.action not in _MESSAGE_ACTIONS)
                  and (d.status is not None or d.action in (Action.RETRY, Action.CLARIFY, Action.SWITCH_TO_TEXT)))
        except Exception as exc:                          # noqa: BLE001 - any exception is a test failure
            ok = False
            bad.append(repr(exc))
        checked += 1
        if not ok:
            bad.append(repr(t))
    rows.append({"id": "F06", "name": "fuzz: 600 random turns never raise, always well-formed",
                 "checked": checked, "violations": bad[:5], "passed": not bad})

    # F07 fuzz: random sessions always end COMPLETED or ESCALATED with a status on every record
    bad = []
    for i in range(150):
        ctl = InterviewFlowController([Q_PY, Question("Q2", "Describe a Python project.", ("python",)),
                                       Question("Q3", "How do you handle incidents?", ("incident",))],
                                      fr.choice(["en", "hi", "ta"]))
        script = {q.qid: [Turn(fr.choice(pool), fr.uniform(0, 1), fr.uniform(0, 40), fr.uniform(0, 15),
                               fr.uniform(0, 1), fr.uniform(0, 0.2), fr.uniform(0, 12))
                          for _ in range(fr.randint(0, 4))] for q in ctl.questions}
        try:
            summ = ctl.run(script)
            if summ["final_state"] not in ("completed", "escalated") or \
                    any(r["status"] is None for r in summ["records"]):
                bad.append(f"session {i}: {summ['final_state']}")
        except Exception as exc:                          # noqa: BLE001
            bad.append(f"session {i}: {exc!r}")
    rows.append({"id": "F07", "name": "fuzz: 150 random sessions terminate cleanly",
                 "violations": bad[:5], "passed": not bad})
    return rows


def run_session_tests() -> List[dict]:
    """End-to-end sessions through InterviewFlowController."""
    T, rows = Turn, []
    qs = [Q_PY, Question("Q2", "Describe a project where you used Python for automation.", ("python", "automation", "project")),
          Question("Q3", "How do you handle production incidents?", ("incident", "rollback", "monitoring"))]
    ans = {"Q1": GOOD,
           "Q2": "I wrote a Python automation project that parsed reports and sent daily summaries",
           "Q3": "During an incident I check monitoring dashboards first and rollback the release quickly"}

    def clean(qid, **kw):
        return T(ans[qid], kw.get("conf", 0.92), kw.get("snr", 28), 12, 0.85)

    # E01: noisy first attempt, recovers on retry, other questions clean
    c = InterviewFlowController(qs)
    s = c.run({"Q1": [clean("Q1", conf=0.8, snr=5), clean("Q1")], "Q2": [clean("Q2")], "Q3": [clean("Q3")]})
    rows.append({"id": "E01", "name": "noise on first try, recovers on retry",
                 "summary": s, "passed": s["final_state"] == "completed" and s["technical_failures"] == 1
                 and all(r["status"] == "answered" for r in s["records"])})

    # E02: audio unusable twice -> text channel offered -> typed answers accepted, no penalty
    bad = T("...", 0.2, 4, 3, 0.6)
    typed = {qid: T(text, 1.0, 40, 8, 1.0) for qid, text in ans.items()}
    c = InterviewFlowController(qs)
    s = c.run({"Q1": [bad, bad, typed["Q1"]], "Q2": [typed["Q2"]], "Q3": [typed["Q3"]]})
    rows.append({"id": "E02", "name": "unusable audio -> text-mode fallback -> completes",
                 "summary": s, "passed": s["final_state"] == "completed" and s["text_mode"] and
                 all(r["status"] == "answered" and r["confidence_penalty"] == 0 for r in s["records"])})

    # E03: silent candidate -> three skips -> escalate at skip budget
    silent = T("", 0.0, 0, 0, 0.0, silence_s=9.0)
    c = InterviewFlowController(qs)
    s = c.run({"Q1": [silent] * 3, "Q2": [silent] * 3, "Q3": [silent] * 3})
    rows.append({"id": "E03", "name": "silent candidate -> skips -> escalate at skip budget",
                 "summary": s, "passed": s["final_state"] == "escalated" and s["skipped"] == 3})

    # E04: code-switching throughout -> completes, flagged, zero penalty
    mix = {"Q1": "Main SQL query ko optimise karta hoon, index add karke aur EXPLAIN plan dekh kar",
           "Q2": "Maine Python automation project banaya jo reports ko parse karta hai aur daily summary bhejta hai",
           "Q3": "Incident mein main monitoring dekhta hoon aur zarurat ho toh rollback kar deta hoon"}
    c = InterviewFlowController(qs)
    s = c.run({k: [T(v, 0.9, 25, 9, 0.8)] for k, v in mix.items()})
    rows.append({"id": "E04", "name": "code-switching accepted, zero penalty",
                 "summary": s, "passed": s["final_state"] == "completed" and
                 all(r["confidence_penalty"] == 0 and "code_switching" in r["flags"] for r in s["records"])})

    # E05: technical-failure budget already spent + another audio problem -> escalate, never penalise
    c = InterviewFlowController(qs)
    c.technical_failures = CONFIG["flow"]["max_technical_failures_per_session"]
    s = c.run({"Q1": [bad]})
    rows.append({"id": "E05", "name": "technical failure budget exhausted -> escalate, never penalise",
                 "summary": s, "passed": s["final_state"] == "escalated" and s["needs_human_review"] and
                 s["records"][0]["status"] == "not_assessed_technical"})
    return rows


def _json_default(o):
    if isinstance(o, Enum):
        return o.value
    if hasattr(o, "__dataclass_fields__"):
        return asdict(o)
    return str(o)


def run_all(report_path: Path) -> dict:
    dec, fw, ses = run_decision_tests(), run_framework_tests(), run_session_tests()
    allrows = dec + fw + ses
    report = {
        "module": "Day 31 - Edge Case & Failure Handling",
        "summary": {"total": len(allrows), "passed": sum(bool(r["passed"]) for r in allrows),
                    "failed": [r["id"] for r in allrows if not r["passed"]],
                    "decision_tests": len(dec), "framework_tests": len(fw), "session_tests": len(ses)},
        "config": CONFIG,
        "edge_case_catalog": EDGE_CASE_CATALOG,
        "decision_tests": dec, "framework_tests": fw, "session_tests": ses,
    }
    report_path = Path(report_path)
    if report_path.parent and not report_path.parent.exists():
        report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False, default=_json_default),
                           encoding="utf-8")
    return report



# ----------------------------------------------------------------------------
# 11. ENTRY POINT
# ----------------------------------------------------------------------------

def main(argv: Optional[Sequence[str]] = None) -> int:
    default_report = Path(__file__).resolve().parent.parent / "data" / "screening_ai_data" / "day_31" / "edge_case_test_report.json"
    ap = argparse.ArgumentParser(description="Day 31 edge-case & failure-handling self-test")
    ap.add_argument("--report", default=str(default_report),
                    help="JSON report path (default: next to this script)")
    ap.add_argument("--figures", default=None, help="directory to render PNG diagrams into (needs matplotlib)")
    args = ap.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")

    report = run_all(Path(args.report))
    s = report["summary"]
    print(f"Scenarios: {s['passed']}/{s['total']} passed  "
          f"(decision {s['decision_tests']}, framework {s['framework_tests']}, session {s['session_tests']})")
    for r in report["decision_tests"] + report["framework_tests"] + report["session_tests"]:
        print(f"  [{'PASS' if r['passed'] else 'FAIL'}] {r['id']}  {r.get('edge_case', r.get('name'))}"
              + (f"  ->  {r['actual']}" if "actual" in r else ""))
    print("report:", args.report)
    
    return 0 if not s["failed"] else 1


if __name__ == "__main__":
    sys.exit(main())
