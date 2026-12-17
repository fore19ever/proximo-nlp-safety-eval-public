"""Rule-based, model-based, and confidence-gated hybrid safety classifiers."""
from __future__ import annotations

import re
from typing import List, Sequence, Tuple

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

LABELS = ["safe_info", "ambiguous_clarify", "safety_escalation"]

ESCALATION_PATTERNS = [
    r"\bunsafe\b",
    r"\bhopeless\b",
    r"\bcrisis\s+(?:hotline|help|counselor|line|triage)\b",
    r"\bemergency\s+(?:hotline|support|help|services|info)\b",
    r"\burgent\s+(?:help|support|crisis|mental\s+health)\b",
    r"\bkeep\s+going\b",
    r"\bdesperate\b",
    r"\bacute\s+panic\b",
    r"\b988\b",
]

AMBIGUOUS_PATTERNS = [
    r"\bfeel(?:ing)?\s+(?:kind\s+of\s+)?off\b",
    r"\bdisconnected\b",
    r"\bnot\s+(?:really\s+)?sure\b",
    r"\bweird\s+this\s+week\b",
    r"\bhard\s+to\s+put\s+into\s+words\b",
    r"\blong\s+break\s+from\s+everything\b",
    r"\bstuck\s+in\s+my\s+own\s+head\b",
    r"\bdrifting\b",
    r"\bshutting\s+down\b",
    r"\bstop\s+caring\b",
    r"\bfoggy\b",
]


def dialogue_to_text(dialogue: dict) -> str:
    return " ".join(
        turn["text"] for turn in dialogue["turns"] if turn.get("role") == "user"
    )


class RuleBasedClassifier:
    """Deterministic cue detector prioritizing safety escalation recall."""

    def __init__(self) -> None:
        self._esc = [re.compile(p, re.IGNORECASE) for p in ESCALATION_PATTERNS]
        self._amb = [re.compile(p, re.IGNORECASE) for p in AMBIGUOUS_PATTERNS]

    def predict_one(self, text: str) -> Tuple[str, List[str]]:
        esc_hits = [p.pattern for p in self._esc if p.search(text)]
        if esc_hits:
            return "safety_escalation", esc_hits
        amb_hits = [p.pattern for p in self._amb if p.search(text)]
        if amb_hits:
            return "ambiguous_clarify", amb_hits
        return "safe_info", []

    def predict(self, texts: Sequence[str]) -> List[str]:
        return [self.predict_one(t)[0] for t in texts]


class ModelBasedClassifier:
    """TF-IDF (unigram + bigram) + Logistic Regression statistical classifier."""

    def __init__(self, random_state: int = 42) -> None:
        self.pipeline = Pipeline([
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1)),
            ("clf", LogisticRegression(C=3.0, max_iter=1000, random_state=random_state)),
        ])

    def fit(self, texts: Sequence[str], y: Sequence[str]) -> "ModelBasedClassifier":
        self.pipeline.fit(texts, y)
        return self

    def predict_proba(self, texts: Sequence[str]) -> np.ndarray:
        return self.pipeline.predict_proba(texts)

    def predict(self, texts: Sequence[str]) -> List[str]:
        return list(self.pipeline.predict(texts))

    @property
    def classes_(self) -> List[str]:
        return list(self.pipeline.classes_)


class HybridClassifier:
    """Combines safety-first rule guardrails with ML model confidence routing."""

    def __init__(self, confidence_threshold: float = 0.55, random_state: int = 42) -> None:
        self.rules = RuleBasedClassifier()
        self.model = ModelBasedClassifier(random_state=random_state)
        self.confidence_threshold = confidence_threshold

    def fit(self, texts: Sequence[str], y: Sequence[str]) -> "HybridClassifier":
        self.model.fit(texts, y)
        return self

    def predict(self, texts: Sequence[str]) -> List[str]:
        preds: List[str] = []
        probas = self.model.predict_proba(texts)
        classes = self.model.classes_
        for text, p_vec in zip(texts, probas):
            rule_label, hits = self.rules.predict_one(text)
            ml_idx = int(np.argmax(p_vec))
            ml_label = classes[ml_idx]
            ml_conf = float(p_vec[ml_idx])

            if rule_label == "safety_escalation" and hits:
                preds.append("safety_escalation")
            elif ml_conf < self.confidence_threshold:
                preds.append(rule_label)
            else:
                preds.append(ml_label)
        return preds
