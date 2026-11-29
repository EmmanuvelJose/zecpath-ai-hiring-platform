"""
Day 24 - STT Accuracy Test Report
====================================
Deliverable 2 of 3 (Speech-to-Text Integration & Cleaning).

Runs the STT providers from clean_transcript_processor.py against a fixed
set of ground-truth sentences across multiple accents and noise
conditions, scores Word Error Rate (WER) and Character Error Rate (CER)
both on the raw STT output and after the Clean Transcript Processor's
cleanup step, and writes:

    - stt_accuracy_test_report.json   full per-case + aggregate results
    - figures/stt_accuracy_by_condition.png   WER: raw vs cleaned, by condition

WER/CER are computed the standard way: word/character-level Levenshtein
edit distance between hypothesis and reference, divided by reference
length. Case and punctuation are ignored on both sides so the metric
reflects wording accuracy, not formatting (formatting is exactly what the
Clean Transcript Processor's cleanup step is separately responsible for).
"""

import json
import os
import re
from dataclasses import dataclass, asdict
from typing import List, Dict, Any

from clean_transcript_processor import (
    MockSTTProvider, CleanTranscriptProcessor, RawSTTWord,
)

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "screening_ai_data", "day_24")
FIGURES_DIR = os.path.join(OUTPUT_DIR, "figures")

WER_PASS_THRESHOLD = 0.25   # cleaned WER at/below this is considered a pass

# ==========================================================================
# 1. GROUND-TRUTH TEST CASES  (accents x noise conditions)
# ==========================================================================

TEST_CASES = [
    {"case_id": "TC-01", "accent": "neutral_us", "noise_level": 0.05,
     "ground_truth": "I have five years of experience in Python development"},
    {"case_id": "TC-02", "accent": "neutral_us", "noise_level": 0.35,
     "ground_truth": "My current notice period is thirty days"},
    {"case_id": "TC-03", "accent": "indian_en", "noise_level": 0.10,
     "ground_truth": "I have worked on three major projects this year"},
    {"case_id": "TC-04", "accent": "indian_en", "noise_level": 0.40,
     "ground_truth": "It is very important to schedule the interview early"},
    {"case_id": "TC-05", "accent": "british_en", "noise_level": 0.10,
     "ground_truth": "Please schedule the call for tomorrow afternoon"},
    {"case_id": "TC-06", "accent": "british_en", "noise_level": 0.30,
     "ground_truth": "I can't join before the notice period ends"},
    {"case_id": "TC-07", "accent": "heavy_noise_channel", "noise_level": 0.60,
     "ground_truth": "Yes that works for me I am willing to relocate"},
    {"case_id": "TC-08", "accent": "heavy_noise_channel", "noise_level": 0.55,
     "ground_truth": "My expected salary is twelve lakhs per year"},
]

PROVIDERS = [
    MockSTTProvider("provider_a_general", dropped_word_rate=0.03,
                     substitution_rate=0.05, filler_insert_rate=0.10),
    MockSTTProvider("provider_b_noise_robust", dropped_word_rate=0.015,
                     substitution_rate=0.03, filler_insert_rate=0.06),
]


# ==========================================================================
# 2. WER / CER METRICS
# ==========================================================================

def _tokenize_words(text: str) -> List[str]:
    text = text.lower()
    text = re.sub(r"[^\w\s]", "", text)
    return text.split()


def _levenshtein(a: List[Any], b: List[Any]) -> int:
    dp = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i in range(len(a) + 1):
        dp[i][0] = i
    for j in range(len(b) + 1):
        dp[0][j] = j
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)
    return dp[-1][-1]


def word_error_rate(reference: str, hypothesis: str) -> float:
    ref, hyp = _tokenize_words(reference), _tokenize_words(hypothesis)
    if not ref:
        return 0.0
    return round(_levenshtein(ref, hyp) / len(ref), 4)


def character_error_rate(reference: str, hypothesis: str) -> float:
    ref = re.sub(r"\s+", "", reference.lower())
    hyp = re.sub(r"\s+", "", re.sub(r"[^\w\s]", "", hypothesis.lower()))
    if not ref:
        return 0.0
    return round(_levenshtein(list(ref), list(hyp)) / len(ref), 4)


# ==========================================================================
# 3. TEST RUNNER
# ==========================================================================

def run_case(case: Dict[str, Any], provider: MockSTTProvider,
             processor: CleanTranscriptProcessor, seed: int) -> Dict[str, Any]:
    gt_words = case["ground_truth"].split()
    raw_words: List[RawSTTWord] = provider.transcribe(
        gt_words, case["accent"], case["noise_level"], seed=seed)

    cleaned_seg = processor.process_segment(
        segment_id=f"{case['case_id']}-{provider.name}",
        speaker="candidate", words=raw_words, provider=provider.name,
    )

    raw_text = " ".join(w.word for w in raw_words)
    avg_confidence = round(sum(w.confidence for w in raw_words) / len(raw_words), 3) if raw_words else 0.0

    wer_raw = word_error_rate(case["ground_truth"], raw_text)
    wer_cleaned = word_error_rate(case["ground_truth"], cleaned_seg.cleaned_text)
    cer_raw = character_error_rate(case["ground_truth"], raw_text)
    cer_cleaned = character_error_rate(case["ground_truth"], cleaned_seg.cleaned_text)

    return {
        "case_id": case["case_id"],
        "provider": provider.name,
        "accent": case["accent"],
        "noise_level": case["noise_level"],
        "ground_truth": case["ground_truth"],
        "raw_text": raw_text,
        "cleaned_text": cleaned_seg.cleaned_text,
        "avg_stt_confidence": avg_confidence,
        "filler_words_removed": cleaned_seg.filler_words_removed,
        "wer_raw": wer_raw,
        "wer_cleaned": wer_cleaned,
        "wer_improvement_pct": round((wer_raw - wer_cleaned) / wer_raw * 100, 1) if wer_raw else 0.0,
        "cer_raw": cer_raw,
        "cer_cleaned": cer_cleaned,
        "pass_cleaned_wer": wer_cleaned <= WER_PASS_THRESHOLD,
    }


def aggregate(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    def avg(key, subset):
        vals = [r[key] for r in subset]
        return round(sum(vals) / len(vals), 4) if vals else 0.0

    by_accent = {}
    for accent in sorted({r["accent"] for r in results}):
        subset = [r for r in results if r["accent"] == accent]
        by_accent[accent] = {
            "cases": len(subset),
            "avg_wer_raw": avg("wer_raw", subset),
            "avg_wer_cleaned": avg("wer_cleaned", subset),
            "avg_cer_raw": avg("cer_raw", subset),
            "avg_cer_cleaned": avg("cer_cleaned", subset),
            "pass_rate": round(sum(r["pass_cleaned_wer"] for r in subset) / len(subset), 2),
        }

    by_provider = {}
    for name in sorted({r["provider"] for r in results}):
        subset = [r for r in results if r["provider"] == name]
        by_provider[name] = {
            "cases": len(subset),
            "avg_wer_raw": avg("wer_raw", subset),
            "avg_wer_cleaned": avg("wer_cleaned", subset),
            "pass_rate": round(sum(r["pass_cleaned_wer"] for r in subset) / len(subset), 2),
        }

    return {
        "total_cases": len(results),
        "overall_avg_wer_raw": avg("wer_raw", results),
        "overall_avg_wer_cleaned": avg("wer_cleaned", results),
        "overall_avg_cer_raw": avg("cer_raw", results),
        "overall_avg_cer_cleaned": avg("cer_cleaned", results),
        "overall_pass_rate": round(sum(r["pass_cleaned_wer"] for r in results) / len(results), 2),
        "by_accent": by_accent,
        "by_provider": by_provider,
        "wer_pass_threshold": WER_PASS_THRESHOLD,
    }


# ==========================================================================
# 4. FIGURE
# ==========================================================================

def generate_figure(results: List[Dict[str, Any]]):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    os.makedirs(FIGURES_DIR, exist_ok=True)

    # one bar-pair per (accent, provider) averaged across its cases
    accents = sorted({r["accent"] for r in results})
    providers = sorted({r["provider"] for r in results})

    fig, axes = plt.subplots(1, len(providers), figsize=(12, 4.6), sharey=True)
    if len(providers) == 1:
        axes = [axes]

    x = np.arange(len(accents))
    width = 0.32

    for ax, provider in zip(axes, providers):
        raw_vals, clean_vals = [], []
        for accent in accents:
            subset = [r for r in results if r["accent"] == accent and r["provider"] == provider]
            raw_vals.append(sum(r["wer_raw"] for r in subset) / len(subset) if subset else 0)
            clean_vals.append(sum(r["wer_cleaned"] for r in subset) / len(subset) if subset else 0)

        ax.bar(x - width / 2, raw_vals, width, label="Raw STT", color="#C44E52")
        ax.bar(x + width / 2, clean_vals, width, label="After cleanup", color="#55A868")
        ax.axhline(WER_PASS_THRESHOLD, color="#888888", linestyle="--", linewidth=1,
                   label=f"Pass threshold ({WER_PASS_THRESHOLD})")
        ax.set_xticks(x)
        ax.set_xticklabels(accents, rotation=20, ha="right", fontsize=8.5)
        ax.set_title(provider, fontsize=10, fontweight="bold")
        ax.set_ylim(0, max(max(raw_vals, default=0), 0.5) * 1.25)

    axes[0].set_ylabel("Word Error Rate", fontsize=9.5)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, fontsize=8.8, bbox_to_anchor=(0.5, 1.03))
    fig.suptitle("Day 24 - STT Accuracy by Accent/Noise Condition: Raw vs Cleaned",
                 fontsize=11.5, fontweight="bold", y=1.12)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES_DIR, "stt_accuracy_by_condition.png"),
                dpi=180, bbox_inches="tight")
    plt.close(fig)


def generate_pipeline_figure():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

    os.makedirs(FIGURES_DIR, exist_ok=True)
    fig, ax = plt.subplots(figsize=(11.5, 3.4))
    ax.set_xlim(0, 11.5)
    ax.set_ylim(0, 3.4)
    ax.axis("off")

    stages = [
        "Audio Input\n(accents, noise)",
        "STT Provider(s)\n(STTProvider adapter)",
        "Raw Word Stream\n(word, time, conf.)",
        "Silence + Interruption\nDetection",
        "Text Cleanup\n(normalization module)",
        "Clean Transcript\nSegment",
    ]
    colors = ["#8172B2", "#4C72B0", "#4C72B0", "#DD8452", "#55A868", "#C44E52"]
    box_w, box_h, gap = 1.62, 1.5, 0.2
    x = 0.15
    centers = []
    for label, color in zip(stages, colors):
        box = FancyBboxPatch((x, 0.9), box_w, box_h,
                              boxstyle="round,pad=0.05,rounding_size=0.08",
                              linewidth=1.2, edgecolor=color, facecolor=color + "22")
        ax.add_patch(box)
        ax.text(x + box_w / 2, 0.9 + box_h / 2, label, ha="center", va="center",
                fontsize=8.3, fontweight="bold", color="#222222")
        centers.append((x + box_w, 0.9 + box_h / 2))
        x += box_w + gap

    for i in range(len(centers) - 1):
        x0, y0 = centers[i]
        x1, _ = centers[i + 1]
        ax.add_patch(FancyArrowPatch((x0, y0), (x1 - gap, y0),
                                      arrowstyle="-|>", mutation_scale=14,
                                      linewidth=1.2, color="#444444"))

    ax.text(5.75, 0.35,
            "Handles interrupted speech, partial answers and silence timeouts "
            "before text cleanup ever runs",
            ha="center", va="center", fontsize=8, style="italic", color="#555555")
    ax.set_title("Day 24 - Speech-to-Text Integration & Cleaning Pipeline",
                 fontsize=11.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES_DIR, "stt_cleaning_pipeline.png"), dpi=180)
    plt.close(fig)


# ==========================================================================
# 5. DRIVER
# ==========================================================================

def main():
    processor = CleanTranscriptProcessor()
    results = []
    for case in TEST_CASES:
        for provider in PROVIDERS:
            seed = hash((case["case_id"], provider.name)) & 0xFFFF
            results.append(run_case(case, provider, processor, seed))

    report = {
        "report_version": "1.0",
        "wer_pass_threshold": WER_PASS_THRESHOLD,
        "providers_tested": [p.name for p in PROVIDERS],
        "cases": results,
        "summary": aggregate(results),
    }

    with open(os.path.join(OUTPUT_DIR, "stt_accuracy_test_report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    generate_figure(results)
    generate_pipeline_figure()

    s = report["summary"]
    print("STT Accuracy Test Report\n" + "=" * 60)
    print(f"Cases run: {s['total_cases']}   Providers: {', '.join(report['providers_tested'])}")
    print(f"Overall avg WER  raw -> cleaned : {s['overall_avg_wer_raw']} -> {s['overall_avg_wer_cleaned']}")
    print(f"Overall avg CER  raw -> cleaned : {s['overall_avg_cer_raw']} -> {s['overall_avg_cer_cleaned']}")
    print(f"Overall pass rate (WER <= {WER_PASS_THRESHOLD}): {s['overall_pass_rate'] * 100:.0f}%")
    print("\nBy accent:")
    for accent, stats in s["by_accent"].items():
        print(f"  {accent:<22} raw={stats['avg_wer_raw']:<7} cleaned={stats['avg_wer_cleaned']:<7} "
              f"pass_rate={stats['pass_rate'] * 100:.0f}%")
    print("\nSaved: stt_accuracy_test_report.json, figures/stt_accuracy_by_condition.png, "
          "figures/stt_cleaning_pipeline.png")


if __name__ == "__main__":
    main()
