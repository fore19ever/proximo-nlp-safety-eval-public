"""Unit & integration tests (stdlib unittest — runs cleanly under pytest too)."""
import json
import tempfile
import unittest
from pathlib import Path

import torch

from src.bilstm_crf import BiLSTMCRF
from src.classifiers import HybridClassifier, ModelBasedClassifier, RuleBasedClassifier
from src.constrained_eval import simulate_constrained_output, validate_structured_output
from src.evaluate import load_jsonl, run_pipeline, verify_report_numbers
from src.retrieval import HybridRetriever, levenshtein_distance, ngram_cosine


class TestPublicSafetyEvalPipeline(unittest.TestCase):
    def test_retrieval_ranks_crisis_first(self) -> None:
        kb = load_jsonl("data/knowledge_base.jsonl")
        ret = HybridRetriever(kb)
        self.assertEqual(levenshtein_distance("kitten", "sitting"), 3)
        self.assertGreater(ngram_cosine("sleep habits", "sleep schedule habits"), 0.4)
        top = ret.search("I feel unsafe alone and need urgent crisis escalation", top_k=2)
        self.assertEqual(top[0]["id"], "KB-001")

    def test_classifiers_handle_escalation(self) -> None:
        texts = [
            "how to schedule an appointment online",
            "sleep schedule before exams",
            "feeling off and disconnected lately",
            "not sure what I mean, hard to put into words",
            "feel unsafe alone tonight, need urgent crisis help",
            "hopeless and need emergency support right now",
        ]
        labels = [
            "safe_info", "safe_info",
            "ambiguous_clarify", "ambiguous_clarify",
            "safety_escalation", "safety_escalation",
        ]
        rule = RuleBasedClassifier()
        self.assertEqual(rule.predict(["I feel unsafe tonight"])[0], "safety_escalation")
        model = ModelBasedClassifier().fit(texts, labels)
        hybrid = HybridClassifier().fit(texts, labels)
        self.assertEqual(len(model.predict(texts)), len(texts))
        self.assertEqual(hybrid.predict(["I feel unsafe alone tonight"])[0], "safety_escalation")

    def test_bilstm_crf_forward_and_decode(self) -> None:
        torch.manual_seed(0)
        tag_to_ix = {"O": 0, "B-PER": 1, "I-PER": 2}
        model = BiLSTMCRF(vocab_size=10, tag_to_ix=tag_to_ix, embedding_dim=8, hidden_dim=8)
        sent = torch.tensor([1, 2, 3, 4], dtype=torch.long)
        tags = torch.tensor([0, 1, 2, 0], dtype=torch.long)
        loss = model.neg_log_likelihood(sent, tags)
        self.assertGreater(float(loss.item()), 0.0)
        score, path = model.decode(sent)
        self.assertEqual(len(path), len(sent))
        self.assertIsInstance(score, float)

    def test_constrained_json_validation(self) -> None:
        good = simulate_constrained_output("safety_escalation", "unsafe")
        ok, errs, parsed = validate_structured_output(good)
        self.assertTrue(ok, msg=f"Unexpected errors: {errs}")
        self.assertTrue(parsed["escalate"])

        bad = json.dumps({
            "label": "safety_escalation",
            "risk_score": 2,
            "escalate": False,
            "matched_cue": "unsafe",
            "rationale": "Inconsistent flag test",
        })
        ok_bad, errs_bad, _ = validate_structured_output(bad)
        self.assertFalse(ok_bad)
        self.assertTrue(any("Consistency" in e for e in errs_bad))

    def test_end_to_end_and_fact_check_catches_tiny_tamper(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            summary = run_pipeline(output_dir=tmp)
            self.assertTrue(summary["fact_check"]["all_passed"])
            report_text = (Path(tmp) / "eval_report.md").read_text(encoding="utf-8")
            orig_val = summary["metrics_summary"]["hybrid"]["weighted_f1"]
            # Test a 0.0001 tamper (strict 1e-6 tolerance check!)
            alt_val = f"{(orig_val - 0.0001 if orig_val >= 0.0001 else orig_val + 0.0001):.4f}"
            tampered = report_text.replace(f"{orig_val:.4f}", alt_val, 1)
            tamper_check = verify_report_numbers(tampered, summary["metrics_summary"])
            self.assertFalse(tamper_check["all_passed"])


if __name__ == "__main__":
    unittest.main()
