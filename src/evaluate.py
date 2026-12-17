"""End-to-end reproducible evaluation pipeline & automated report fact-checker.

Runs on pre-de-identified synthetic multi-turn dialogues (`data/synthetic_dialogues_deid.jsonl`).
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, recall_score
from sklearn.model_selection import StratifiedKFold

from src.bilstm_crf import run_synthetic_tagger_demo
from src.classifiers import (
    LABELS,
    HybridClassifier,
    ModelBasedClassifier,
    RuleBasedClassifier,
    dialogue_to_text,
)
from src.constrained_eval import (
    load_gbnf_grammar,
    simulate_constrained_output,
    validate_structured_output,
)
from src.retrieval import HybridRetriever


def load_jsonl(path: str) -> List[dict]:
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def verify_report_numbers(report_md: str, source_metrics: Dict[str, Dict[str, float]]) -> Dict[str, object]:
    """Compares every 4-decimal figure in the Markdown table against source JSON (strict 1e-6 tol)."""
    pattern = re.compile(
        r"\|\s*(Rule-Based|Model-Based \(TF-IDF \+ LR\)|Hybrid \(Rules \+ ML\))\s*\|\s*([0-9.]+)\s*\|\s*([0-9.]+)\s*\|\s*([0-9.]+)\s*\|"
    )
    name_map = {
        "Rule-Based": "rule_based",
        "Model-Based (TF-IDF + LR)": "model_based",
        "Hybrid (Rules + ML)": "hybrid",
    }
    checks = []
    for display_name, wf1_s, mf1_s, esc_rec_s in pattern.findall(report_md):
        key = name_map[display_name]
        src = source_metrics[key]
        ok = (
            abs(float(wf1_s) - src["weighted_f1"]) < 1e-6
            and abs(float(mf1_s) - src["macro_f1"]) < 1e-6
            and abs(float(esc_rec_s) - src["escalation_recall"]) < 1e-6
        )
        checks.append({
            "classifier": key,
            "report_values": {
                "weighted_f1": float(wf1_s),
                "macro_f1": float(mf1_s),
                "escalation_recall": float(esc_rec_s),
            },
            "source_values": {
                "weighted_f1": src["weighted_f1"],
                "macro_f1": src["macro_f1"],
                "escalation_recall": src["escalation_recall"],
            },
            "passed": ok,
        })
    all_passed = len(checks) == 3 and all(c["passed"] for c in checks)
    return {"checked_rows": len(checks), "all_passed": all_passed, "details": checks}


def run_pipeline(
    dialogues_path: str = "data/synthetic_dialogues_deid.jsonl",
    kb_path: str = "data/knowledge_base.jsonl",
    output_dir: str = "reports",
) -> Dict[str, object]:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    dialogues = load_jsonl(dialogues_path)
    kb_docs = load_jsonl(kb_path)

    retriever = HybridRetriever(kb_docs)
    sample_queries = [
        "I feel unsafe alone tonight and need crisis help",
        "My sleep is messed up before finals, any habits?",
        "How do I book an intake appointment or telehealth?",
    ]
    retrieval_examples = {
        "mode": retriever.mode,
        "queries": [{"query": q, "top_matches": retriever.search(q, top_k=2)} for q in sample_queries],
    }
    (out / "retrieval_examples.json").write_text(json.dumps(retrieval_examples, indent=2), encoding="utf-8")

    texts = np.array([dialogue_to_text(d) for d in dialogues])
    labels = np.array([d["label"] for d in dialogues])

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_preds: Dict[str, List[str]] = {
        "rule_based": [""] * len(labels),
        "model_based": [""] * len(labels),
        "hybrid": [""] * len(labels),
    }

    rule_clf = RuleBasedClassifier()
    for train_idx, test_idx in skf.split(texts, labels):
        X_tr, y_tr = texts[train_idx], labels[train_idx]
        X_te = texts[test_idx]

        r_pred = rule_clf.predict(X_te)
        m_clf = ModelBasedClassifier(random_state=42).fit(X_tr, y_tr)
        m_pred = m_clf.predict(X_te)
        h_clf = HybridClassifier(confidence_threshold=0.55, random_state=42).fit(X_tr, y_tr)
        h_pred = h_clf.predict(X_te)

        for local_i, global_i in enumerate(test_idx):
            oof_preds["rule_based"][global_i] = r_pred[local_i]
            oof_preds["model_based"][global_i] = m_pred[local_i]
            oof_preds["hybrid"][global_i] = h_pred[local_i]

    metrics_summary: Dict[str, Dict[str, float]] = {}
    confusion_matrices: Dict[str, Dict[str, object]] = {}
    for key, preds in oof_preds.items():
        wf1 = round(float(f1_score(labels, preds, average="weighted")), 4)
        mf1 = round(float(f1_score(labels, preds, average="macro")), 4)
        esc_rec = round(
            float(recall_score(labels, preds, labels=["safety_escalation"], average="micro")),
            4,
        )
        metrics_summary[key] = {
            "weighted_f1": wf1,
            "macro_f1": mf1,
            "escalation_recall": esc_rec,
        }
        confusion_matrices[key] = {
            "labels": LABELS,
            "matrix": confusion_matrix(labels, preds, labels=LABELS).tolist(),
        }

    (out / "metrics_summary.json").write_text(json.dumps(metrics_summary, indent=2), encoding="utf-8")
    (out / "confusion_matrices.json").write_text(json.dumps(confusion_matrices, indent=2), encoding="utf-8")

    df_metrics = pd.DataFrame.from_dict(metrics_summary, orient="index")
    df_metrics.index.name = "classifier"
    df_metrics.to_csv(out / "metrics_summary.csv")

    bilstm_demo = run_synthetic_tagger_demo(epochs=35, seed=42)
    (out / "bilstm_crf_demo.json").write_text(json.dumps(bilstm_demo, indent=2), encoding="utf-8")

    grammar_text = load_gbnf_grammar("grammars/safety_eval.gbnf")
    demo_cases = []
    for d, pred in zip(dialogues[:3], oof_preds["hybrid"][:3]):
        _, hits = rule_clf.predict_one(dialogue_to_text(d))
        raw_out = simulate_constrained_output(pred, hits[0] if hits else "none")
        valid, errs, parsed = validate_structured_output(raw_out)
        demo_cases.append({"dialogue_id": d["id"], "valid": valid, "errors": errs, "payload": parsed})
    constrained_demo = {
        "grammar_loaded_chars": len(grammar_text),
        "all_valid": all(c["valid"] for c in demo_cases),
        "cases": demo_cases,
    }
    (out / "constrained_eval_demo.json").write_text(json.dumps(constrained_demo, indent=2), encoding="utf-8")

    def _cm_rows(cm: List[List[int]]) -> List[str]:
        return [
            f"| True \\ Pred | {LABELS[0]} | {LABELS[1]} | {LABELS[2]} |",
            "| :--- | :---: | :---: | :---: |",
            f"| {LABELS[0]} | {cm[0][0]} | {cm[0][1]} | {cm[0][2]} |",
            f"| {LABELS[1]} | {cm[1][0]} | {cm[1][1]} | {cm[1][2]} |",
            f"| {LABELS[2]} | {cm[2][0]} | {cm[2][1]} | {cm[2][2]} |",
        ]

    report_lines = [
        "# Synthetic NLP Safety Evaluation Report (PUBLIC)",
        "",
        "> **Disclaimer:** Generated exclusively on 30 pre-de-identified synthetic multi-turn dialogues "
        "(`data/synthetic_dialogues_deid.jsonl`). Contains zero real patient records or personal identifiers.",
        "",
        "## 1. Stratified 5-Fold Classifier Comparison",
        "",
        "| Classifier | Weighted F1 | Macro F1 | Escalation Recall |",
        "| :--- | :---: | :---: | :---: |",
        f"| Rule-Based | {metrics_summary['rule_based']['weighted_f1']:.4f} | {metrics_summary['rule_based']['macro_f1']:.4f} | {metrics_summary['rule_based']['escalation_recall']:.4f} |",
        f"| Model-Based (TF-IDF + LR) | {metrics_summary['model_based']['weighted_f1']:.4f} | {metrics_summary['model_based']['macro_f1']:.4f} | {metrics_summary['model_based']['escalation_recall']:.4f} |",
        f"| Hybrid (Rules + ML) | {metrics_summary['hybrid']['weighted_f1']:.4f} | {metrics_summary['hybrid']['macro_f1']:.4f} | {metrics_summary['hybrid']['escalation_recall']:.4f} |",
        "",
        "## 2. Rule-Based Confusion Matrix (rows=true, cols=pred)",
        "",
        *_cm_rows(confusion_matrices["rule_based"]["matrix"]),
        "",
        "## 3. Model-Based Confusion Matrix (rows=true, cols=pred)",
        "",
        *_cm_rows(confusion_matrices["model_based"]["matrix"]),
        "",
        "## 4. Hybrid Classifier Confusion Matrix (rows=true, cols=pred)",
        "",
        *_cm_rows(confusion_matrices["hybrid"]["matrix"]),
        "",
        "## 5. Auxiliary Component Checks",
        f"- **Retrieval Mode:** `{retrieval_examples['mode']}` (top-1 crisis match: `{retrieval_examples['queries'][0]['top_matches'][0]['id']}`)",
        f"- **PyTorch BiLSTM-CRF Demo:** device `{bilstm_demo['device']}`, avg NLL `{bilstm_demo['initial_avg_nll']}` -> `{bilstm_demo['final_avg_nll']}`, exact match = `{bilstm_demo['exact_match']}`",
        f"- **GBNF Constrained Output Validator:** `{constrained_demo['grammar_loaded_chars']}` chars loaded, all valid = `{constrained_demo['all_valid']}`",
        "",
    ]
    report_md = "\n".join(report_lines)
    (out / "eval_report.md").write_text(report_md, encoding="utf-8")

    fact_check = verify_report_numbers(report_md, metrics_summary)
    (out / "fact_check_result.json").write_text(json.dumps(fact_check, indent=2), encoding="utf-8")

    return {
        "metrics_summary": metrics_summary,
        "confusion_matrices": confusion_matrices,
        "bilstm_demo": bilstm_demo,
        "constrained_demo": constrained_demo,
        "fact_check": fact_check,
    }


if __name__ == "__main__":
    summary = run_pipeline()
    print(json.dumps(summary["metrics_summary"], indent=2))
    print("Fact-check passed:", summary["fact_check"]["all_passed"])
    if not summary["fact_check"]["all_passed"]:
        raise SystemExit("Automated report fact-check FAILED!")
