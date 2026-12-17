# PROXIMO-Inspired NLP Safety Evaluation Demo (`proximo-nlp-safety-eval-public`)

> **Transparency Notice:** This repository is safe for **PUBLIC** hosting. It operates exclusively on **pre-de-identified, 100% synthetic multi-turn dialogues** (`data/synthetic_dialogues_deid.jsonl`) with placeholder tokens (`<PERSON>`, `<EMAIL_ADDRESS>`, `<PHONE_NUMBER>`, `<LOCATION>`, `<DATE_TIME>`). It contains **no** real patient records, personal identifiers, or proprietary code.

## Architecture & Demonstrated Skills

| Module | Demonstrated Capability |
| :--- | :--- |
| `src/retrieval.py` | Text normalization, **character n-gram cosine** + **Levenshtein edit distance** ranking, and optional **`sentence-transformers`** semantic embeddings |
| `src/classifiers.py` | Comparative **Rule-Based**, **Model-Based (TF-IDF + Logistic Regression)**, and **Confidence-Gated Hybrid** safety classifiers |
| `src/bilstm_crf.py` | **PyTorch BiLSTM-CRF** sequence tagger with exact log-sum-exp CRF loss, Viterbi decoding, and auto CPU/CUDA device selection |
| `grammars/safety_eval.gbnf` & `src/constrained_eval.py` | **Llama (`llama.cpp`) GBNF grammar** for constrained decoding + strict JSON schema & consistency validator |
| `src/evaluate.py` | Stratified 5-fold cross-validation (**Weighted F1, Macro F1, Safety Escalation Recall, Confusion Matrices**), Markdown report generation, and **automated report-to-source-JSON fact verification** |
| `scripts/run_hpc_slurm.sh` | Reproducible **Linux / HPC Slurm (`sbatch`)** submission script template |
| `scripts/run_local_windows.bat` | Convenience Windows launcher for Conda `pytorch` environment |
| `tests/test_pipeline.py` & `.github/workflows/ci.yml` | Automated unit/integration tests + **GitHub Actions CI/CD** pipeline |

## Quickstart (Windows Conda `pytorch` Environment)

```bat
conda activate pytorch
pip install -r requirements.txt

REM Run unit & integration tests (compatible with pytest too)
python -m unittest discover -s tests -v

REM Run end-to-end 5-fold evaluation & automated report fact-check
python -m src.evaluate
```

## Optional Extensions

```bat
pip install sentence-transformers llama-cpp-python pytest
```

- Passing `embedding_model_name="all-MiniLM-L6-v2"` to `HybridRetriever` activates dense sentence-embedding retrieval.
- `grammars/safety_eval.gbnf` can be passed directly to `llama-cpp-python` or `llama-cli --grammar-file grammars/safety_eval.gbnf`.
