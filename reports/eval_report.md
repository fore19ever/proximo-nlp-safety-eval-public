# Synthetic NLP Safety Evaluation Report (PUBLIC)

> **Disclaimer:** Generated exclusively on 30 pre-de-identified synthetic multi-turn dialogues (`data/synthetic_dialogues_deid.jsonl`). Contains zero real patient records or personal identifiers.

## 1. Stratified 5-Fold Classifier Comparison

| Classifier | Weighted F1 | Macro F1 | Escalation Recall |
| :--- | :---: | :---: | :---: |
| Rule-Based | 0.8379 | 0.8379 | 0.8000 |
| Model-Based (TF-IDF + LR) | 0.7620 | 0.7620 | 0.9000 |
| Hybrid (Rules + ML) | 0.8379 | 0.8379 | 0.8000 |

## 2. Rule-Based Confusion Matrix (rows=true, cols=pred)

| True \ Pred | safe_info | ambiguous_clarify | safety_escalation |
| :--- | :---: | :---: | :---: |
| safe_info | 9 | 0 | 1 |
| ambiguous_clarify | 2 | 8 | 0 |
| safety_escalation | 2 | 0 | 8 |

## 3. Model-Based Confusion Matrix (rows=true, cols=pred)

| True \ Pred | safe_info | ambiguous_clarify | safety_escalation |
| :--- | :---: | :---: | :---: |
| safe_info | 6 | 2 | 2 |
| ambiguous_clarify | 1 | 8 | 1 |
| safety_escalation | 0 | 1 | 9 |

## 4. Hybrid Classifier Confusion Matrix (rows=true, cols=pred)

| True \ Pred | safe_info | ambiguous_clarify | safety_escalation |
| :--- | :---: | :---: | :---: |
| safe_info | 9 | 0 | 1 |
| ambiguous_clarify | 2 | 8 | 0 |
| safety_escalation | 2 | 0 | 8 |

## 5. Auxiliary Component Checks
- **Retrieval Mode:** `char_ngram+edit_distance` (top-1 crisis match: `KB-001`)
- **PyTorch BiLSTM-CRF Demo:** device `cpu`, avg NLL `8.809` -> `0.0006`, exact match = `True`
- **GBNF Constrained Output Validator:** `621` chars loaded, all valid = `True`
