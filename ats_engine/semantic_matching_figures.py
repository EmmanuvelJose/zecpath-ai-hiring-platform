"""
Generates every figure used in the Day 12 write-up:
  1. architecture_diagram.png   - pipeline / system architecture
  2. similarity_heatmap.png     - resume x job overall match-score matrix
  3. threshold_tuning.png       - F1 vs. threshold sweep
  4. confusion_matrix.png       - confusion matrix at the tuned threshold
  5. section_breakdown.png      - per-section (skills/experience/projects) scores

Run after / alongside semantic_matching_engine.py:
    python3 semantic_matching_figures.py
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

from semantic_matching_engine import (
    OUT_DIR, SECTIONS, SemanticMatchingEngine, ResumeJDScorer,
    sample_data, tune_threshold, build_accuracy_report,
)

plt.rcParams["font.family"] = "DejaVu Sans"

COLORS = {
    "bg": "#F7F8FA",
    "box": "#E8EEFC",
    "box_edge": "#3B5FE0",
    "accent": "#3B5FE0",
    "accent2": "#16A085",
    "text": "#1F2937",
}


# ---------------------------------------------------------------------------
# 1. Architecture diagram
# ---------------------------------------------------------------------------
def draw_architecture_diagram():
    fig, ax = plt.subplots(figsize=(11, 6.5))
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 6.5)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    def box(x, y, w, h, text, fc=COLORS["box"], ec=COLORS["box_edge"], fontsize=10.5, fontweight="bold"):
        rect = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.12",
                               linewidth=1.8, edgecolor=ec, facecolor=fc)
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
                 fontsize=fontsize, fontweight=fontweight, color=COLORS["text"], wrap=True)

    def arrow(x1, y1, x2, y2):
        a = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=16,
                             linewidth=1.6, color=COLORS["accent"])
        ax.add_patch(a)

    # Inputs
    box(0.3, 5.0, 2.2, 0.9, "Resume\n(raw text / PDF)", fc="#FFF3E0", ec="#E08A00")
    box(0.3, 3.6, 2.2, 0.9, "Job Description\n(raw text)", fc="#FFF3E0", ec="#E08A00")

    # Section splitting
    box(3.1, 4.3, 2.3, 1.5, "Section Parser\nSkills | Experience |\nProjects", fc="#EEF2FF")

    arrow(2.5, 5.45, 3.1, 5.2)
    arrow(2.5, 4.05, 3.1, 4.7)

    # Embedding
    box(6.0, 4.3, 2.4, 1.5, "Semantic Embedder\nTF-IDF -> LSA (SVD)\n(dense vectors)")
    arrow(5.4, 5.05, 6.0, 5.05)

    # Similarity
    box(8.9, 4.3, 1.9, 1.5, "Cosine\nSimilarity\nper section")
    arrow(8.4, 5.05, 8.9, 5.05)

    # Scorer
    box(6.0, 2.2, 2.4, 1.4, "Resume<->JD Scorer\nweighted blend ->\n0-100 match score")
    arrow(9.85, 4.3, 7.6, 3.6)
    arrow(7.2, 4.3, 7.2, 3.6)

    # Threshold tuning
    box(3.1, 2.2, 2.3, 1.4, "Threshold Tuning\n(F1-optimal cut-off)")
    arrow(6.0, 2.9, 5.4, 2.9)

    # Output
    box(6.0, 0.3, 2.4, 1.4, "Match Verdict\nStrong / Moderate /\nWeak + score")
    arrow(7.2, 2.2, 7.2, 1.7)

    # Accuracy report
    box(8.9, 0.3, 1.9, 1.4, "Accuracy\nReport\n(P/R/F1, CM)")
    arrow(8.4, 1.0, 8.9, 1.0)
    arrow(3.1, 2.6, 6.0, 1.0)

    ax.text(5.5, 6.2, "Semantic Matching Engine - Architecture", ha="center",
            fontsize=15, fontweight="bold", color=COLORS["text"])

    fig.tight_layout()
    fig.savefig(OUT_DIR / "architecture_diagram.png", dpi=180, facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Run the engine once to get real numbers for the charts
# ---------------------------------------------------------------------------
def run_engine():
    candidates, jobs, ground_truth = sample_data()
    engine = SemanticMatchingEngine(n_components=32).fit(candidates, jobs)
    scorer = ResumeJDScorer(engine)
    results = scorer.score_all(candidates, jobs)
    lookup = {(r.candidate, r.job): r for r in results}
    ordered_results = [lookup[(c, j)] for c, j, _ in ground_truth]
    labels = [lbl for _, _, lbl in ground_truth]
    return candidates, jobs, ordered_results, labels


# ---------------------------------------------------------------------------
# 2. Similarity heatmap (resume x job overall score)
# ---------------------------------------------------------------------------
def draw_similarity_heatmap(candidates, jobs, engine_scorer):
    matrix = np.zeros((len(candidates), len(jobs)))
    for i, c in enumerate(candidates):
        for j, job in enumerate(jobs):
            matrix[i, j] = engine_scorer.score(c, job).overall_score

    fig, ax = plt.subplots(figsize=(7.5, 5))
    im = ax.imshow(matrix, cmap="Blues", vmin=0, vmax=max(matrix.max(), 1))

    ax.set_xticks(range(len(jobs)))
    ax.set_xticklabels([j.title for j in jobs], rotation=20, ha="right", fontsize=9)
    ax.set_yticks(range(len(candidates)))
    ax.set_yticklabels([c.name for c in candidates], fontsize=9)

    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            val = matrix[i, j]
            color = "white" if val > matrix.max() * 0.6 else COLORS["text"]
            ax.text(j, i, f"{val:.1f}", ha="center", va="center", fontsize=9, color=color)

    ax.set_title("Resume <-> JD Similarity Scorer\nOverall Match Score (0-100)", fontsize=12, fontweight="bold")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Match score")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "similarity_heatmap.png", dpi=180, facecolor="white")
    plt.close(fig)
    return matrix


# ---------------------------------------------------------------------------
# 3. Threshold tuning curve
# ---------------------------------------------------------------------------
def draw_threshold_tuning(results, labels):
    from sklearn.metrics import precision_recall_fscore_support
    scores = [r.overall_score for r in results]
    thresholds = np.arange(0, 100.5, 0.5)
    f1s, precisions, recalls = [], [], []
    for t in thresholds:
        preds = [1 if s >= t else 0 for s in scores]
        p, r, f1, _ = precision_recall_fscore_support(labels, preds, average="binary", zero_division=0)
        f1s.append(f1)
        precisions.append(p)
        recalls.append(r)

    best_t, best_f1 = tune_threshold(scores, labels)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(thresholds, f1s, label="F1 score", color=COLORS["accent"], linewidth=2)
    ax.plot(thresholds, precisions, label="Precision", color=COLORS["accent2"], linewidth=1.5, linestyle="--")
    ax.plot(thresholds, recalls, label="Recall", color="#E08A00", linewidth=1.5, linestyle=":")
    ax.axvline(best_t, color="red", linewidth=1.2, linestyle="-.",
               label=f"Chosen threshold = {best_t:.1f}")
    ax.set_xlabel("Match-score threshold")
    ax.set_ylabel("Metric value")
    ax.set_title("Similarity Threshold Tuning", fontsize=12, fontweight="bold")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "threshold_tuning.png", dpi=180, facecolor="white")
    plt.close(fig)
    return best_t, best_f1


# ---------------------------------------------------------------------------
# 4. Confusion matrix
# ---------------------------------------------------------------------------
def draw_confusion_matrix(report):
    cm = report["confusion_matrix"]
    matrix = np.array([
        [cm["true_negative"], cm["false_positive"]],
        [cm["false_negative"], cm["true_positive"]],
    ])
    fig, ax = plt.subplots(figsize=(5.5, 5))
    im = ax.imshow(matrix, cmap="Blues")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Predicted: No Match", "Predicted: Match"])
    ax.set_yticklabels(["Actual: No Match", "Actual: Match"])
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(matrix[i, j]), ha="center", va="center",
                    fontsize=16, fontweight="bold",
                    color="white" if matrix[i, j] > matrix.max() / 2 else COLORS["text"])
    ax.set_title(
        f"Confusion Matrix @ threshold={report['threshold_used']:.1f}\n"
        f"Accuracy={report['accuracy']*100:.1f}%  F1={report['f1_score']:.2f}",
        fontsize=11, fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(OUT_DIR / "confusion_matrix.png", dpi=180, facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 5. Section score breakdown (stacked/grouped bar)
# ---------------------------------------------------------------------------
def draw_section_breakdown(results):
    labels_names = [f"{r.candidate.split()[0]}\nvs {r.job.split()[0]}" for r in results]
    skills = [r.section_scores["skills"] * 100 for r in results]
    exp = [r.section_scores["experience"] * 100 for r in results]
    proj = [r.section_scores["projects"] * 100 for r in results]

    x = np.arange(len(results))
    width = 0.25
    fig, ax = plt.subplots(figsize=(12, 5.5))
    ax.bar(x - width, skills, width, label="Skills", color=COLORS["accent"])
    ax.bar(x, exp, width, label="Experience", color=COLORS["accent2"])
    ax.bar(x + width, proj, width, label="Projects", color="#E08A00")

    ax.set_xticks(x)
    ax.set_xticklabels(labels_names, fontsize=8)
    ax.set_ylabel("Similarity (%)")
    ax.set_title("Per-Section Semantic Similarity: Skills vs Experience vs Projects",
                 fontsize=12, fontweight="bold")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "section_breakdown.png", dpi=180, facecolor="white")
    plt.close(fig)


def main():
    draw_architecture_diagram()
    candidates, jobs, results, labels = run_engine()

    engine = SemanticMatchingEngine(n_components=32).fit(candidates, jobs)
    scorer = ResumeJDScorer(engine)
    draw_similarity_heatmap(candidates, jobs, scorer)

    best_t, best_f1 = draw_threshold_tuning(results, labels)
    report = build_accuracy_report(results, labels, best_t)
    draw_confusion_matrix(report)
    draw_section_breakdown(results)

    print("Figures written to", OUT_DIR)
    for p in sorted(OUT_DIR.glob("*.png")):
        print(" -", p.name)


if __name__ == "__main__":
    main()
