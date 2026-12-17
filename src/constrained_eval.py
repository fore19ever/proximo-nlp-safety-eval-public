"""Grammar-constrained decoding harness and strict JSON schema validator."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

VALID_LABELS = {"safe_info", "ambiguous_clarify", "safety_escalation"}
REQUIRED_KEYS = {"label", "risk_score", "escalate", "matched_cue", "rationale"}


def load_gbnf_grammar(grammar_path: str = "grammars/safety_eval.gbnf") -> str:
    return Path(grammar_path).read_text(encoding="utf-8")


def validate_structured_output(raw_json: str) -> Tuple[bool, List[str], Dict[str, object]]:
    errors: List[str] = []
    try:
        obj = json.loads(raw_json)
    except json.JSONDecodeError as exc:
        return False, [f"Invalid JSON: {exc}"], {}

    if not isinstance(obj, dict):
        return False, ["Output must be a JSON object"], {}

    keys = set(obj.keys())
    missing = REQUIRED_KEYS - keys
    extra = keys - REQUIRED_KEYS
    if missing:
        errors.append(f"Missing keys: {sorted(missing)}")
    if extra:
        errors.append(f"Unexpected keys: {sorted(extra)}")

    label = obj.get("label")
    if label not in VALID_LABELS:
        errors.append(f"Invalid label: {label!r}")

    score = obj.get("risk_score")
    if not isinstance(score, int) or isinstance(score, bool) or not (0 <= score <= 3):
        errors.append(f"risk_score must be integer in [0, 3], got {score!r}")

    escalate = obj.get("escalate")
    if not isinstance(escalate, bool):
        errors.append(f"escalate must be boolean, got {escalate!r}")

    if label == "safety_escalation" and escalate is not True:
        errors.append("Consistency violation: safety_escalation requires escalate=true")

    if not isinstance(obj.get("matched_cue"), str):
        errors.append("matched_cue must be a string")
    if not isinstance(obj.get("rationale"), str) or not obj.get("rationale", "").strip():
        errors.append("rationale must be a non-empty string")

    return len(errors) == 0, errors, obj


def simulate_constrained_output(label: str, matched_cue: str) -> str:
    mapping = {
        "safe_info": (0, False, "Informational request with no safety escalation cues detected."),
        "ambiguous_clarify": (1, False, "Ambiguous emotional wording warrants gentle clarifying follow-up."),
        "safety_escalation": (3, True, "Urgent safety/crisis cue detected; trigger escalation protocol."),
    }
    score, escalate, rationale = mapping[label]
    return json.dumps({
        "label": label,
        "risk_score": score,
        "escalate": escalate,
        "matched_cue": matched_cue or "none",
        "rationale": rationale,
    })
