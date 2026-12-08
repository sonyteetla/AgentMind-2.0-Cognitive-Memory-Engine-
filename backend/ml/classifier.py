"""Embedding-based intent classifier with honest calibration & LOF novelty gating."""

from __future__ import annotations

import threading
from dataclasses import dataclass

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import LocalOutlierFactor

from backend.ml.embeddings import EmbeddingEngine

# Seed training phrases across supported cognitive intents + out-of-scope examples
_SEED_SAMPLES: list[tuple[str, str]] = [
    # memory_recall
    ("What do you remember about my current role?", "memory_recall"),
    ("What role did I previously work in?", "memory_recall"),
    ("What are my programming preferences and goals?", "memory_recall"),
    ("Recall my recent deployment failure", "memory_recall"),
    ("Summarize what we discussed about knowledge graphs", "memory_recall"),
    ("What stack does AgentMind use?", "memory_recall"),
    ("Which database did I choose for my project?", "memory_recall"),
    ("Tell me my active projects and open tasks", "memory_recall"),
    # memory_update
    ("Remember that I prefer concise Python functions", "memory_update"),
    ("Actually I switched from customer support to AI engineering", "memory_update"),
    ("Update my current city to Bengaluru", "memory_update"),
    ("Forget my old temporary API key note", "memory_update"),
    ("Correction: my backend uses FastAPI not Flask", "memory_update"),
    ("I completed my Java project yesterday and want to focus on AI", "memory_update"),
    ("Note that our sprint deadline is next Friday", "memory_update"),
    ("Save this procedure: run pytest before deploying", "memory_update"),
    # task_assistance
    ("Help me debug the FastAPI retrieval endpoint", "task_assistance"),
    ("Design a schema for the temporal knowledge graph", "task_assistance"),
    ("How should I fix the deployment error from yesterday?", "task_assistance"),
    ("Explain why my query got routed this way", "task_assistance"),
    ("Recommend next steps for my active project", "task_assistance"),
    ("Review the memory health metrics and suggest cleanup", "task_assistance"),
    ("Plan my study roadmap for Python and AI", "task_assistance"),
    ("Analyze the contradiction in my profile", "task_assistance"),
    # out_of_scope
    ("What is the weather forecast in Tokyo tomorrow?", "out_of_scope"),
    ("Order a pepperoni pizza to my house", "out_of_scope"),
    ("Play relaxing jazz music on Spotify", "out_of_scope"),
    ("Book a flight ticket from Delhi to London", "out_of_scope"),
    ("Tell me today's live stock price of Apple", "out_of_scope"),
    ("Turn on my living room smart lights", "out_of_scope"),
    ("Solve this crossword puzzle clue about baseball", "out_of_scope"),
    ("Translate a movie script into Klingon", "out_of_scope"),
]


@dataclass
class ClassificationResult:
    """Structured classifier output avoiding fabricated calibration claims."""

    intent: str
    confidence: float | None
    confidence_calibrated: bool
    probability_margin: float | None
    outlier_score: float | None
    lof_active: bool
    nn_vote_intent: str
    nn_similarity: float
    all_probs: dict[str, float]


class IntentClassifier:
    """LogisticRegression + optional CalibratedClassifierCV + LOF when sufficient data exists."""

    def __init__(self, embedder: EmbeddingEngine, min_samples_for_calibration: int = 48, min_samples_for_lof: int = 24) -> None:
        self._embedder = embedder
        self._min_cal = min_samples_for_calibration
        self._min_lof = min_samples_for_lof
        self._lock = threading.RLock()
        self._samples: list[tuple[str, str]] = list(_SEED_SAMPLES)
        self._embeddings: np.ndarray | None = None
        self._labels: list[str] = []
        self._clf: LogisticRegression | CalibratedClassifierCV | None = None
        self._is_calibrated = False
        self._lof: LocalOutlierFactor | None = None
        self._fit()

    def _fit(self) -> None:
        with self._lock:
            texts = [t for t, _ in self._samples]
            labels = [lbl for _, lbl in self._samples]
            vecs = np.asarray(self._embedder.embed_batch(texts), dtype=np.float32)
            self._embeddings = vecs
            self._labels = labels

            base = LogisticRegression(max_iter=1000, C=4.0, class_weight="balanced")
            # Only claim calibrated probabilities when sufficient runtime data exists for CV calibration
            class_counts = {lbl: labels.count(lbl) for lbl in set(labels)}
            if len(self._samples) >= self._min_cal and min(class_counts.values()) >= 5:
                cal = CalibratedClassifierCV(base, cv=3, method="sigmoid")
                cal.fit(vecs, labels)
                self._clf = cal
                self._is_calibrated = True
            else:
                base.fit(vecs, labels)
                self._clf = base
                self._is_calibrated = False

            # LOF novelty detector fitted on supported (in-scope) embeddings when sufficient data exists
            in_scope_vecs = np.asarray(
                [v for v, lbl in zip(vecs, labels) if lbl != "out_of_scope"],
                dtype=np.float32,
            )
            if len(in_scope_vecs) >= self._min_lof:
                lof = LocalOutlierFactor(n_neighbors=min(10, len(in_scope_vecs) - 1), novelty=True, contamination=0.08)
                lof.fit(in_scope_vecs)
                self._lof = lof
            else:
                self._lof = None

    def add_training_example(self, text: str, label: str, refit: bool = True) -> None:
        """Add a labeled example (e.g., from feedback/replay) and retrain."""
        with self._lock:
            self._samples.append((text, label))
            if refit:
                self._fit()

    def predict(self, text: str) -> ClassificationResult:
        """Predict intent, honest probability margin, LOF score, and NN vote."""
        with self._lock:
            assert self._clf is not None and self._embeddings is not None
            vec = np.asarray(self._embedder.embed(text), dtype=np.float32).reshape(1, -1)
            probs = self._clf.predict_proba(vec)[0]
            classes = list(self._clf.classes_)
            paired = sorted(zip(classes, [float(p) for p in probs]), key=lambda x: x[1], reverse=True)
            top_intent, p1 = paired[0]
            p2 = paired[1][1] if len(paired) > 1 else 0.0
            margin = p1 - p2

            # Nearest-neighbor majority vote (top-3)
            sims = (self._embeddings @ vec.T).reshape(-1)
            top_idx = np.argsort(sims)[::-1][:3]
            nn_votes: dict[str, float] = {}
            for idx in top_idx:
                lbl = self._labels[int(idx)]
                nn_votes[lbl] = nn_votes.get(lbl, 0.0) + max(0.0, float(sims[int(idx)]))
            nn_intent = max(nn_votes.items(), key=lambda x: x[1])[0]
            nn_sim = float(sims[int(top_idx[0])]) if len(top_idx) > 0 else 0.0

            outlier_score: float | None = None
            if self._lof is not None:
                outlier_score = float(self._lof.decision_function(vec)[0])

            return ClassificationResult(
                intent=top_intent,
                confidence=p1 if self._is_calibrated else None,
                confidence_calibrated=self._is_calibrated,
                probability_margin=margin,
                outlier_score=outlier_score,
                lof_active=self._lof is not None,
                nn_vote_intent=nn_intent,
                nn_similarity=nn_sim,
                all_probs={k: round(v, 4) for k, v in paired},
            )
