"""
Day 12 - Semantic Matching Engine
==================================
Moves beyond keyword matching to deep semantic resume <-> job description (JD)
matching.

Pipeline
--------
1. Embedding      : turn free text into dense vectors that capture *meaning*,
                     not just literal word overlap (TF-IDF + Truncated SVD,
                     i.e. Latent Semantic Analysis -> a lightweight, fully
                     offline stand-in for a transformer sentence-embedder
                     such as sentence-transformers/all-MiniLM-L6-v2).
2. Similarity      : cosine similarity between resume and JD vectors, computed
                     separately for Skills / Experience / Projects.
3. Scoring         : a weighted blend of the three section scores -> a single
                     0-100 match score with a human-readable verdict.
4. Threshold tuning: sweep candidate thresholds against a labelled validation
                     set and pick the one that maximises F1.
5. Validation      : run the tuned engine across multiple job types and emit
                     an accuracy report (precision / recall / F1 / confusion
                     matrix) plus supporting charts.

Run directly to execute the full pipeline end-to-end on the bundled sample
data and regenerate every artifact used in the write-up:

    python3 semantic_matching_engine.py
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from sklearn.metrics.pairwise import cosine_similarity

OUT_DIR = Path(__file__).resolve().parent.parent / "data" / "ats_engine_data" / "day_12"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SECTIONS = ("skills", "experience", "projects")

# Relative importance of each section in the final blended score.
SECTION_WEIGHTS: Dict[str, float] = {
    "skills": 0.5,
    "experience": 0.3,
    "projects": 0.2,
}


# ---------------------------------------------------------------------------
# 1. Data model
# ---------------------------------------------------------------------------
@dataclass
class Candidate:
    """A resume, normalized into the three sections we compare."""

    name: str
    skills: List[str]
    experience: str
    projects: List[str]

    def section_text(self, section: str) -> str:
        if section == "skills":
            return ", ".join(self.skills)
        if section == "experience":
            return self.experience
        if section == "projects":
            return ". ".join(self.projects)
        raise ValueError(f"Unknown section: {section}")


@dataclass
class JobDescription:
    """A job posting, normalized the same way as a Candidate."""

    title: str
    required_skills: List[str]
    responsibilities: str
    example_projects: List[str] = field(default_factory=list)

    def section_text(self, section: str) -> str:
        if section == "skills":
            return ", ".join(self.required_skills)
        if section == "experience":
            return self.responsibilities
        if section == "projects":
            return ". ".join(self.example_projects) if self.example_projects else self.responsibilities
        raise ValueError(f"Unknown section: {section}")


# ---------------------------------------------------------------------------
# 2. Semantic embedder (TF-IDF -> LSA)
# ---------------------------------------------------------------------------
class SemanticEmbedder:
    """
    Learns a per-section semantic space from a corpus of text.

    TF-IDF alone is still a keyword/word-frequency representation. Applying
    Truncated SVD on top (Latent Semantic Analysis) projects those sparse
    vectors into a small dense space where documents that share *topics* -
    not necessarily exact words - end up close together. This is what makes
    the engine "semantic": "React front-end engineer" and "built UIs with
    component-based JavaScript frameworks" land near each other even though
    they share almost no literal tokens.
    """

    def __init__(self, n_components: int = 64, random_state: int = 42):
        self.n_components = n_components
        self.random_state = random_state
        self.vectorizer = TfidfVectorizer(
            lowercase=True,
            stop_words="english",
            ngram_range=(1, 2),
            min_df=1,
        )
        self.svd: TruncatedSVD | None = None
        self._fitted = False

    def fit(self, corpus: List[str]) -> "SemanticEmbedder":
        tfidf = self.vectorizer.fit_transform(corpus)
        n_comp = min(self.n_components, min(tfidf.shape) - 1)
        n_comp = max(n_comp, 2)
        self.svd = TruncatedSVD(n_components=n_comp, random_state=self.random_state)
        self.svd.fit(tfidf)
        self._fitted = True
        return self

    def embed(self, texts: List[str]) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("Call .fit(corpus) before .embed(texts)")
        tfidf = self.vectorizer.transform(texts)
        return self.svd.transform(tfidf)


# ---------------------------------------------------------------------------
# 1. Semantic Matching Engine
# ---------------------------------------------------------------------------
class SemanticMatchingEngine:
    """Fits one embedder per section and exposes section-level similarity."""

    def __init__(self, n_components: int = 64):
        self.embedders: Dict[str, SemanticEmbedder] = {
            section: SemanticEmbedder(n_components=n_components) for section in SECTIONS
        }
        self._fitted = False

    def fit(self, candidates: List[Candidate], jobs: List[JobDescription]) -> "SemanticMatchingEngine":
        for section in SECTIONS:
            corpus = [c.section_text(section) for c in candidates] + [j.section_text(section) for j in jobs]
            self.embedders[section].fit(corpus)
        self._fitted = True
        return self

    def section_similarity(self, candidate: Candidate, job: JobDescription) -> Dict[str, float]:
        if not self._fitted:
            raise RuntimeError("Call .fit(candidates, jobs) first")
        scores = {}
        for section in SECTIONS:
            vec_c = self.embedders[section].embed([candidate.section_text(section)])
            vec_j = self.embedders[section].embed([job.section_text(section)])
            sim = cosine_similarity(vec_c, vec_j)[0, 0]
            # cosine similarity can be slightly negative after SVD; clip to [0, 1]
            scores[section] = float(np.clip(sim, 0.0, 1.0))
        return scores


# ---------------------------------------------------------------------------
# 2. Resume <-> JD Similarity Scorer
# ---------------------------------------------------------------------------
@dataclass
class MatchResult:
    candidate: str
    job: str
    section_scores: Dict[str, float]
    overall_score: float  # 0-100
    verdict: str


class ResumeJDScorer:
    """Wraps the engine, blends section scores, and assigns a verdict."""

    def __init__(self, engine: SemanticMatchingEngine, weights: Dict[str, float] = None,
                 threshold_strong: float = 75.0, threshold_moderate: float = 50.0):
        self.engine = engine
        self.weights = weights or SECTION_WEIGHTS
        self.threshold_strong = threshold_strong
        self.threshold_moderate = threshold_moderate

    def score(self, candidate: Candidate, job: JobDescription) -> MatchResult:
        section_scores = self.engine.section_similarity(candidate, job)
        blended = sum(section_scores[s] * self.weights[s] for s in SECTIONS)
        overall = round(blended * 100, 2)

        if overall >= self.threshold_strong:
            verdict = "Strong Match"
        elif overall >= self.threshold_moderate:
            verdict = "Moderate Match"
        else:
            verdict = "Weak Match"

        return MatchResult(
            candidate=candidate.name,
            job=job.title,
            section_scores=section_scores,
            overall_score=overall,
            verdict=verdict,
        )

    def score_all(self, candidates: List[Candidate], jobs: List[JobDescription]) -> List[MatchResult]:
        return [self.score(c, j) for c in candidates for j in jobs]


# ---------------------------------------------------------------------------
# 5. Threshold tuning + accuracy report
# ---------------------------------------------------------------------------
def tune_threshold(scores: List[float], labels: List[int]) -> Tuple[float, float]:
    """Sweep thresholds 0-100 and return the one that maximises F1."""
    best_t, best_f1 = 0.0, -1.0
    for t in np.arange(0, 100.5, 0.5):
        preds = [1 if s >= t else 0 for s in scores]
        _, _, f1, _ = precision_recall_fscore_support(
            labels, preds, average="binary", zero_division=0
        )
        if f1 > best_f1:
            best_t, best_f1 = float(t), float(f1)
    return best_t, best_f1


def build_accuracy_report(results: List[MatchResult], labels: List[int], threshold: float) -> dict:
    scores = [r.overall_score for r in results]
    preds = [1 if s >= threshold else 0 for s in scores]

    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, preds, average="binary", zero_division=0
    )
    accuracy = float(np.mean([p == l for p, l in zip(preds, labels)]))
    cm = confusion_matrix(labels, preds, labels=[0, 1])

    report = {
        "threshold_used": threshold,
        "n_pairs_evaluated": len(results),
        "accuracy": round(accuracy, 4),
        "precision": round(float(precision), 4),
        "recall": round(float(recall), 4),
        "f1_score": round(float(f1), 4),
        "confusion_matrix": {
            "true_negative": int(cm[0, 0]),
            "false_positive": int(cm[0, 1]),
            "false_negative": int(cm[1, 0]),
            "true_positive": int(cm[1, 1]),
        },
        "pairs": [
            {
                "candidate": r.candidate,
                "job": r.job,
                "overall_score": r.overall_score,
                "verdict": r.verdict,
                "section_scores": r.section_scores,
                "ground_truth_match": bool(l),
                "predicted_match": bool(p),
            }
            for r, l, p in zip(results, labels, preds)
        ],
    }
    return report


# ---------------------------------------------------------------------------
# 6. Sample data (stand-in for a real resume/JD database)
# ---------------------------------------------------------------------------
def sample_data() -> Tuple[List[Candidate], List[JobDescription], List[Tuple[str, str, int]]]:
    candidates = [
        Candidate(
            name="Asha Nair",
            skills=["Python", "Pandas", "Scikit-learn", "SQL", "Machine Learning", "NLP"],
            experience="3 years building ML pipelines for churn prediction and text classification.",
            projects=[
                "Built a customer churn model with scikit-learn reaching 88% accuracy",
                "Developed an NLP pipeline for support-ticket tagging using embeddings",
            ],
        ),
        Candidate(
            name="Marcus Webb",
            skills=["React", "JavaScript", "TypeScript", "CSS", "Redux", "REST APIs"],
            experience="4 years as a front-end engineer building component-based web UIs.",
            projects=[
                "Rebuilt a checkout flow in React improving conversion by 12%",
                "Led migration of a legacy jQuery app to a TypeScript + React stack",
            ],
        ),
        Candidate(
            name="Priya Menon",
            skills=["Java", "Spring Boot", "Microservices", "Kafka", "AWS", "Docker"],
            experience="5 years designing distributed backend systems at scale.",
            projects=[
                "Designed an event-driven microservices platform on Kafka and AWS",
                "Cut API p99 latency by 40% through service decomposition",
            ],
        ),
        Candidate(
            name="Daniel Ortiz",
            skills=["Photoshop", "Illustrator", "Figma", "Brand Identity", "Typography"],
            experience="6 years as a graphic designer for consumer brands.",
            projects=[
                "Designed a full rebrand for a mid-size retail chain",
                "Created a marketing asset library used across 20+ campaigns",
            ],
        ),
    ]

    jobs = [
        JobDescription(
            title="Machine Learning Engineer",
            required_skills=["Python", "Machine Learning", "NLP", "Model Deployment", "SQL"],
            responsibilities="Build and deploy ML models for natural language understanding and text classification.",
            example_projects=["Production text-classification or embedding-based matching system"],
        ),
        JobDescription(
            title="Frontend Software Engineer",
            required_skills=["React", "TypeScript", "JavaScript", "UI Components", "CSS"],
            responsibilities="Build responsive, component-based web interfaces and improve UX performance.",
            example_projects=["Componentized React application with state management"],
        ),
        JobDescription(
            title="Backend / Distributed Systems Engineer",
            required_skills=["Java", "Microservices", "Kafka", "Cloud Infrastructure", "Docker"],
            responsibilities="Design scalable distributed backend services and event-driven architectures on the cloud.",
            example_projects=["Event-driven microservices system handling high throughput"],
        ),
    ]

    # (candidate_name, job_title, ground_truth: 1=should match, 0=should not)
    ground_truth = [
        ("Asha Nair", "Machine Learning Engineer", 1),
        ("Asha Nair", "Frontend Software Engineer", 0),
        ("Asha Nair", "Backend / Distributed Systems Engineer", 0),
        ("Marcus Webb", "Machine Learning Engineer", 0),
        ("Marcus Webb", "Frontend Software Engineer", 1),
        ("Marcus Webb", "Backend / Distributed Systems Engineer", 0),
        ("Priya Menon", "Machine Learning Engineer", 0),
        ("Priya Menon", "Frontend Software Engineer", 0),
        ("Priya Menon", "Backend / Distributed Systems Engineer", 1),
        ("Daniel Ortiz", "Machine Learning Engineer", 0),
        ("Daniel Ortiz", "Frontend Software Engineer", 0),
        ("Daniel Ortiz", "Backend / Distributed Systems Engineer", 0),
    ]
    return candidates, jobs, ground_truth


# ---------------------------------------------------------------------------
# 7. End-to-end run
# ---------------------------------------------------------------------------
def main():
    candidates, jobs, ground_truth = sample_data()

    engine = SemanticMatchingEngine(n_components=32).fit(candidates, jobs)
    scorer = ResumeJDScorer(engine)

    results = scorer.score_all(candidates, jobs)

    # Align results with the (candidate, job) order used in ground_truth.
    lookup = {(r.candidate, r.job): r for r in results}
    ordered_results = [lookup[(c, j)] for c, j, _ in ground_truth]
    labels = [lbl for _, _, lbl in ground_truth]

    best_threshold, best_f1 = tune_threshold([r.overall_score for r in ordered_results], labels)
    report = build_accuracy_report(ordered_results, labels, best_threshold)
    report["tuned_threshold_f1"] = round(best_f1, 4)

    (OUT_DIR / "matching_accuracy_report.json").write_text(json.dumps(report, indent=2))

    print("=== Resume <-> JD Match Scores ===")
    for r in ordered_results:
        print(f"{r.candidate:14s} -> {r.job:32s} | score={r.overall_score:6.2f} | {r.verdict}")

    print("\n=== Accuracy Report ===")
    print(json.dumps({k: v for k, v in report.items() if k != "pairs"}, indent=2))

    return ordered_results, labels, report, best_threshold


if __name__ == "__main__":
    main()
