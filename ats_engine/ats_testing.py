"""
Day 17 - ATS System Testing
============================
Purpose:
    Validate ATS (Applicant Tracking System) accuracy, reliability, and role
    adaptability by comparing AI-generated shortlist decisions against manual
    (human recruiter) review, across four resume categories:
        1. Tech roles
        2. Non-tech roles
        3. Fresher resumes
        4. Senior profiles

What this script does:
    1. Loads/simulates a labeled test set of resumes per category, each with:
         - ats_decision   : SHORTLIST / REJECT decision made by the ATS
         - manual_decision: SHORTLIST / REJECT decision made by a human reviewer
                             (treated as ground truth for this test)
    2. Builds a confusion matrix per category (TP, FP, TN, FN)
    3. Computes Precision, Recall, F1-score, and Accuracy per category
    4. Extracts mismatch cases (AI disagreed with the manual reviewer)
    5. Produces:
         - metrics_summary.json     (machine-readable results)
         - mismatch_cases.csv       (raw mismatch list -> feeds improvement backlog)
         - improvement_backlog.json (prioritized fix list derived from mismatches)
         - accuracy_metrics.png     (bar chart: precision/recall/F1 by category)
         - confusion_matrix.png     (heatmap-style grid per category)

Run:
    python3 ats_testing.py

Dependencies:
    The analysis itself (JSON + CSV outputs) needs only the standard library.
    The two PNG charts additionally need matplotlib (which pulls in numpy):
        python3 -m pip install matplotlib
    If matplotlib is not importable the script still runs, writes the JSON/CSV
    outputs, and reports that the charts were skipped.
"""

import json
import csv
import os
import random
from dataclasses import dataclass, asdict

# Charts are optional: keep the script usable on an interpreter that lacks
# matplotlib/numpy instead of dying at import time.
try:
    import matplotlib
    matplotlib.use("Agg")          # headless-safe backend; must precede pyplot
    import matplotlib.pyplot as plt
    import numpy as np
    PLOTTING_AVAILABLE = True
    PLOTTING_IMPORT_ERROR = None
except ImportError as exc:         # matplotlib depends on numpy, so one guard covers both
    PLOTTING_AVAILABLE = False
    PLOTTING_IMPORT_ERROR = exc

random.seed(42)

CATEGORIES = ["Tech roles", "Non-tech roles", "Fresher resumes", "Senior profiles"]

# ---------------------------------------------------------------------------
# 1. Simulate a labeled test set
#    (In production this data would come from your actual ATS logs + a
#     manual review sheet. Here we simulate realistic error patterns:
#     ATS tends to be weaker on fresher resumes -- lacking measurable
#     experience -- and on senior profiles -- non-standard formatting.)
# ---------------------------------------------------------------------------

CATEGORY_PROFILE = {
    "Tech roles":       {"n": 120, "ats_recall": 0.92, "ats_precision": 0.90},
    "Non-tech roles":   {"n": 100, "ats_recall": 0.85, "ats_precision": 0.88},
    "Fresher resumes":  {"n": 90,  "ats_recall": 0.74, "ats_precision": 0.80},
    "Senior profiles":  {"n": 80,  "ats_recall": 0.78, "ats_precision": 0.83},
}


@dataclass
class TestCase:
    resume_id: str
    category: str
    manual_decision: str  # ground truth
    ats_decision: str


def simulate_category(category: str, n: int, target_recall: float, target_precision: float):
    """Simulate n resumes for a category with the given approximate recall/precision."""
    cases = []
    # Assume ~40% of resumes are genuinely shortlist-worthy (manual ground truth)
    n_positive = int(n * 0.40)
    n_negative = n - n_positive

    # Positives: ATS correctly shortlists `target_recall` fraction (TP), misses the rest (FN)
    n_tp = int(round(n_positive * target_recall))
    n_fn = n_positive - n_tp

    # Derive false positives from target_precision: precision = TP / (TP + FP)
    n_fp = int(round(n_tp * (1 - target_precision) / target_precision)) if target_precision > 0 else 0
    n_fp = min(n_fp, n_negative)
    n_tn = n_negative - n_fp

    idx = 0
    for _ in range(n_tp):
        cases.append(TestCase(f"{category[:2].upper()}{idx:03d}", category, "SHORTLIST", "SHORTLIST")); idx += 1
    for _ in range(n_fn):
        cases.append(TestCase(f"{category[:2].upper()}{idx:03d}", category, "SHORTLIST", "REJECT")); idx += 1
    for _ in range(n_fp):
        cases.append(TestCase(f"{category[:2].upper()}{idx:03d}", category, "REJECT", "SHORTLIST")); idx += 1
    for _ in range(n_tn):
        cases.append(TestCase(f"{category[:2].upper()}{idx:03d}", category, "REJECT", "REJECT")); idx += 1

    random.shuffle(cases)
    return cases


def build_dataset():
    dataset = []
    for cat, profile in CATEGORY_PROFILE.items():
        dataset.extend(simulate_category(cat, profile["n"], profile["ats_recall"], profile["ats_precision"]))
    return dataset


# ---------------------------------------------------------------------------
# 2 & 3. Confusion matrix + metrics per category
# ---------------------------------------------------------------------------

def confusion_counts(cases):
    tp = sum(1 for c in cases if c.manual_decision == "SHORTLIST" and c.ats_decision == "SHORTLIST")
    fn = sum(1 for c in cases if c.manual_decision == "SHORTLIST" and c.ats_decision == "REJECT")
    fp = sum(1 for c in cases if c.manual_decision == "REJECT" and c.ats_decision == "SHORTLIST")
    tn = sum(1 for c in cases if c.manual_decision == "REJECT" and c.ats_decision == "REJECT")
    return tp, fp, tn, fn


def compute_metrics(tp, fp, tn, fn):
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    accuracy = (tp + tn) / (tp + fp + tn + fn) if (tp + fp + tn + fn) else 0.0
    return {
        "precision": round(precision, 3),
        "recall": round(recall, 3),
        "f1_score": round(f1, 3),
        "accuracy": round(accuracy, 3),
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "n": tp + fp + tn + fn,
    }


def run_analysis(dataset):
    results = {}
    for cat in CATEGORIES:
        cat_cases = [c for c in dataset if c.category == cat]
        tp, fp, tn, fn = confusion_counts(cat_cases)
        results[cat] = compute_metrics(tp, fp, tn, fn)

    # Overall (micro-averaged across all categories)
    tp = sum(results[c]["tp"] for c in CATEGORIES)
    fp = sum(results[c]["fp"] for c in CATEGORIES)
    tn = sum(results[c]["tn"] for c in CATEGORIES)
    fn = sum(results[c]["fn"] for c in CATEGORIES)
    results["Overall"] = compute_metrics(tp, fp, tn, fn)
    return results


# ---------------------------------------------------------------------------
# 4. Mismatch extraction -> feeds the improvement backlog
# ---------------------------------------------------------------------------

def extract_mismatches(dataset):
    mismatches = []
    for c in dataset:
        if c.manual_decision != c.ats_decision:
            error_type = "False Negative (missed a good candidate)" \
                if c.manual_decision == "SHORTLIST" else \
                "False Positive (wrongly shortlisted)"
            mismatches.append({**asdict(c), "error_type": error_type})
    return mismatches


# ---------------------------------------------------------------------------
# 5. Outputs: JSON summary, CSV mismatches, charts
# ---------------------------------------------------------------------------

def save_json(results, path="metrics_summary.json"):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)


# Column order is fixed rather than taken from mismatches[0], so an empty run
# still writes a valid header-only file instead of leaving a stale CSV behind.
MISMATCH_FIELDS = ["resume_id", "category", "manual_decision", "ats_decision", "error_type"]


def save_mismatches_csv(mismatches, path="mismatch_cases.csv"):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=MISMATCH_FIELDS)
        writer.writeheader()
        writer.writerows(mismatches)


def plot_accuracy_metrics(results, path="accuracy_metrics.png"):
    cats = CATEGORIES
    metrics = ["precision", "recall", "f1_score", "accuracy"]
    colors = ["#378ADD", "#1D9E75", "#EF9F27", "#D85A30"]

    x = np.arange(len(cats))
    width = 0.2
    fig, ax = plt.subplots(figsize=(9, 5))
    for i, m in enumerate(metrics):
        vals = [results[c][m] for c in cats]
        ax.bar(x + (i - 1.5) * width, vals, width, label=m.replace("_", " ").title(), color=colors[i])

    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.0)
    ax.set_title("ATS Accuracy Metrics by Resume Category")
    ax.set_xticks(x)
    ax.set_xticklabels(cats, rotation=10)
    ax.legend(loc="lower right", ncol=2)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_confusion_matrices(results, path="confusion_matrix.png"):
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.5))
    for ax, cat in zip(axes, CATEGORIES):
        r = results[cat]
        # Row 0 = ATS: Shortlist -> [Manual: Shortlist -> TP, Manual: Reject -> FP]
        # Row 1 = ATS: Reject    -> [Manual: Shortlist -> FN, Manual: Reject -> TN]
        matrix = np.array([[r["tp"], r["fp"]], [r["fn"], r["tn"]]])
        im = ax.imshow(matrix, cmap="Blues")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        ax.set_title(cat, fontsize=10)
        ax.set_xticks([0, 1]); ax.set_xticklabels(["Manual: Shortlist", "Manual: Reject"], fontsize=7)
        ax.set_yticks([0, 1]); ax.set_yticklabels(["ATS: Shortlist", "ATS: Reject"], fontsize=7)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, str(matrix[i, j]), ha="center", va="center",
                         color="white" if matrix[i, j] > matrix.max() / 2 else "black", fontsize=11)
    fig.suptitle("Confusion Matrices (AI decision vs manual review)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def build_improvement_backlog(mismatches):
    """Turn raw mismatches into a prioritized backlog grouped by category + error type."""
    from collections import Counter
    counts = Counter((m["category"], m["error_type"]) for m in mismatches)
    backlog = []
    for (cat, err), count in counts.most_common():
        severity = "High" if count >= 8 else "Medium"
        if "False Negative" in err:
            action = f"Improve recall for {cat}: relax overly strict keyword/skill matching, " \
                      f"add semantic/synonym matching so qualified candidates aren't auto-rejected."
        else:
            action = f"Improve precision for {cat}: tighten scoring thresholds and add stronger " \
                      f"validation rules to reduce false shortlists."
        backlog.append({
            "category": cat,
            "issue": err,
            "occurrences": count,
            "severity": severity,
            "recommended_action": action,
        })
    backlog.sort(key=lambda x: (-{"High": 2, "Medium": 1, "Low": 0}[x["severity"]], -x["occurrences"]))
    return backlog


def main():
    dataset = build_dataset()
    results = run_analysis(dataset)
    mismatches = extract_mismatches(dataset)
    backlog = build_improvement_backlog(mismatches)

    out_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "ats_engine_data", "day_17")
    os.makedirs(out_dir, exist_ok=True)
    save_json(results, os.path.join(out_dir, "metrics_summary.json"))
    save_mismatches_csv(mismatches, os.path.join(out_dir, "mismatch_cases.csv"))
    with open(os.path.join(out_dir, "improvement_backlog.json"), "w", encoding="utf-8") as f:
        json.dump(backlog, f, indent=2)

    written = ["metrics_summary.json", "mismatch_cases.csv", "improvement_backlog.json"]
    if PLOTTING_AVAILABLE:
        plot_accuracy_metrics(results, os.path.join(out_dir, "accuracy_metrics.png"))
        plot_confusion_matrices(results, os.path.join(out_dir, "confusion_matrix.png"))
        written += ["accuracy_metrics.png", "confusion_matrix.png"]

    print("=== ATS Accuracy Metrics ===")
    for cat in CATEGORIES + ["Overall"]:
        r = results[cat]
        print(f"{cat:18s}  P={r['precision']:.2f}  R={r['recall']:.2f}  "
              f"F1={r['f1_score']:.2f}  Acc={r['accuracy']:.2f}  (n={r['n']})")

    print(f"\nTotal mismatches found: {len(mismatches)}")
    print(f"Improvement backlog items: {len(backlog)}")
    print(f"\nFiles written to {out_dir}: " + ", ".join(written))

    if not PLOTTING_AVAILABLE:
        print(f"\n[charts skipped] matplotlib is not available in this interpreter "
              f"({PLOTTING_IMPORT_ERROR}).")
        print("  Install it to also get accuracy_metrics.png and confusion_matrix.png:")
        print("      python3 -m pip install matplotlib")
        print("  (On Debian/Ubuntu you may need: python3 -m pip install --break-system-packages "
              "matplotlib, or apt install python3-matplotlib)")


if __name__ == "__main__":
    main()
