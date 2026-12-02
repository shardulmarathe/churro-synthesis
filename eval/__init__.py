"""Scorer for CHURRO-Synthesis (docs/CONTRACTS.md section 4).

Package entry point: re-exports the metric, bootstrap, and parser API used by cli.py and the tests,
and defines POLICY_NOTICE and SCORER_ID, which every report and scored file is stamped with.
Ported from PR #2 `canonical_eval/`; stdlib plus numpy only, with `editdistance` optional.
"""
from __future__ import annotations

SCORER_ID = "eval_v1"

POLICY_NOTICE = (
    "DO NOT use this scorer to rescore the locked OCR-JIT Clm or CATMuS tests, or any number "
    "already reported, unless explicitly approved later as a separately labelled side-by-side rescore."
)

from .bootstrap import (
    DEFAULT_B,
    DEFAULT_SEED,
    HardwareParityError,
    cluster_bootstrap,
    compare_models,
    holm_step_down,
    summarize_model_records,
    verify_hardware_parity,
)
from .metrics import (
    GENTLE_MIN_REPS,
    GENTLE_MIN_SPAN,
    gentle_trim,
    letters,
    levenshtein,
    norm_diplomatic,
    score_prediction,
    skel,
    skel_text,
)
from .xml_parser import parse_churro_native_xml

__all__ = [
    "DEFAULT_B",
    "DEFAULT_SEED",
    "GENTLE_MIN_REPS",
    "GENTLE_MIN_SPAN",
    "HardwareParityError",
    "POLICY_NOTICE",
    "SCORER_ID",
    "cluster_bootstrap",
    "compare_models",
    "gentle_trim",
    "holm_step_down",
    "letters",
    "levenshtein",
    "norm_diplomatic",
    "parse_churro_native_xml",
    "score_prediction",
    "skel",
    "skel_text",
    "summarize_model_records",
    "verify_hardware_parity",
]
