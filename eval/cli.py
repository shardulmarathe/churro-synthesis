#!/usr/bin/env python3
"""CPU CLI for the CHURRO-Synthesis scorer: `score` (one model) and `compare` (several models, paired book bootstrap).

Reads the contract's reference JSONL (`{id, ref, book}`) and prediction JSONL (`{id, pred, native_xml?,
gpu?, finish?}`), joins them by id, and scores each item with metrics.score_prediction(). `score`
writes the scored JSONL and prints a summary. `compare` writes the report JSON defined in
docs/CONTRACTS.md section 4. Nothing here touches the network or a GPU.

POLICY: never use this to rescore the locked OCR-JIT Clm or CATMuS tests, or any number already
reported, except as a separately labelled side-by-side rescore approved by the lead.
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path
from typing import Mapping, Sequence

from . import POLICY_NOTICE, SCORER_ID
from .bootstrap import (
    DEFAULT_B,
    DEFAULT_SEED,
    compare_models,
    holm_step_down,
    summarize_model_records,
    verify_hardware_parity,
)
from .metrics import GENTLE_MIN_REPS, GENTLE_MIN_SPAN, score_prediction


def _load_jsonl(path: Path) -> list[dict[str, object]]:
    """Read a JSONL file into a list of dicts, skipping blank lines.

    Called by score_cmd, compare_cmd and tests for both reference and prediction files. Raises on
    malformed JSON, which is the intended behaviour: a broken input line must stop the run.
    """
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def join_refs_preds(
    refs: Sequence[Mapping[str, object]],
    preds: Sequence[Mapping[str, object]],
) -> list[tuple[Mapping[str, object], Mapping[str, object]]]:
    """Pair each reference row with the prediction row that has the same `id`, in reference-file order.

    Called by score_records() before any scoring happens. Raises ValueError on duplicate ids in
    either file, or when the two id sets differ, so a missing or extra prediction cannot quietly
    shrink the denominator.
    GOTCHA: ids are compared as strings. Ids "1" and 1 in different files count as the same item.
    """
    ref_map = {str(r["id"]): r for r in refs}
    pred_map = {str(p["id"]): p for p in preds}
    if len(ref_map) != len(refs):
        raise ValueError("Duplicate ids in reference file")
    if len(pred_map) != len(preds):
        raise ValueError("Duplicate ids in prediction file")
    if set(ref_map) != set(pred_map):
        only_ref = sorted(set(ref_map) - set(pred_map))[:5]
        only_pred = sorted(set(pred_map) - set(ref_map))[:5]
        raise ValueError(f"Reference/prediction id mismatch: only_ref={only_ref}, only_pred={only_pred}")
    return [(r, pred_map[str(r["id"])]) for r in refs]


def score_records(
    refs: Sequence[Mapping[str, object]],
    preds: Sequence[Mapping[str, object]],
    *,
    gentle_min_reps: int = GENTLE_MIN_REPS,
    gentle_min_span: int = GENTLE_MIN_SPAN,
) -> list[dict[str, object]]:
    """Score every joined (reference, prediction) pair and return one flat record per item.

    Called by score_cmd and compare_cmd. Each record carries id, book, gpu, finish, and all metric
    fields from score_prediction(), so compare_models() and summarize_model_records() read the same
    shape the score subcommand writes. Calls join_refs_preds() first.
    """
    out: list[dict[str, object]] = []
    for ref_row, pred_row in join_refs_preds(refs, preds):
        if pred_row.get("pred") is None:
            raise ValueError(f"Prediction {pred_row['id']!r} has no 'pred' field")
        metrics = score_prediction(
            str(pred_row["pred"]),
            str(ref_row["ref"]),
            is_native_xml=bool(pred_row.get("native_xml")),
            gentle_min_reps=gentle_min_reps,
            gentle_min_span=gentle_min_span,
        )
        rec: dict[str, object] = {
            "id": str(ref_row["id"]),
            "book": str(ref_row["book"]),
            "gpu": pred_row.get("gpu"),
            "finish": pred_row.get("finish"),
        }
        rec.update(metrics)
        rec["scorer"] = SCORER_ID
        out.append(rec)
    return out


def score_cmd(args: argparse.Namespace) -> int:
    """Handle `score`: write scored JSONL for one model and print its summary as JSON.

    Refuses to write over the reference or prediction input. Prints POLICY_NOTICE alongside the
    summary so every printed number carries the non-rewrite policy.
    """
    refs_path = Path(args.refs).resolve()
    preds_path = Path(args.preds).resolve()
    out_path = Path(args.output).resolve()
    if out_path in (refs_path, preds_path):
        raise SystemExit("Refusing to overwrite an input JSONL; pass a distinct --output path.")

    scored = score_records(
        _load_jsonl(refs_path),
        _load_jsonl(preds_path),
        gentle_min_reps=args.gentle_min_reps,
        gentle_min_span=args.gentle_min_span,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for rec in scored:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    summary = summarize_model_records(scored)
    print(json.dumps({"policy_notice": POLICY_NOTICE, "output": str(out_path), "summary": summary}, indent=2))
    return 0


def _parse_preds_spec(spec: str) -> tuple[str, Path]:
    """Split one `NAME=PATH` argument into its model name and path; reject anything else.

    Called by compare_cmd for each --preds value. Raises SystemExit with the offending string so the
    error names the bad argument rather than a generic failure.
    """
    if "=" not in spec:
        raise SystemExit(f"Invalid --preds argument {spec!r}; expected NAME=PATH")
    name, raw_path = spec.split("=", 1)
    name = name.strip()
    if not name:
        raise SystemExit(f"Empty model name in --preds argument {spec!r}")
    return name, Path(raw_path.strip())


def compare_cmd(args: argparse.Namespace) -> int:
    """Handle `compare`: score every prediction file against the references, run the planned pairwise book bootstrap, write report JSON.

    Primary comparisons (trim_letter, Holm across the pair family) go in `comparisons`; the
    diplomatic raw CER comparisons go in `comparisons_secondary_trim_diplomatic_raw` with no Holm
    correction. With no --pair flags, every unordered pair of models is planned, in the order given.
    The hardware-parity check runs over all models; overrides are stamped into the report.
    """
    refs = _load_jsonl(Path(args.refs))
    models: dict[str, list[dict[str, object]]] = {}
    for spec in args.preds:
        name, path = _parse_preds_spec(spec)
        if name in models:
            raise SystemExit(f"Duplicate model name {name!r} in --preds")
        models[name] = score_records(
            refs,
            _load_jsonl(path),
            gentle_min_reps=args.gentle_min_reps,
            gentle_min_span=args.gentle_min_span,
        )

    allow_missing_gpu = bool(args.allow_missing_gpu)
    allow_mismatch = bool(args.allow_hardware_mismatch)
    parity_all = verify_hardware_parity(
        models,
        require_single_sku=not allow_missing_gpu,
        strict=not allow_mismatch,
    )

    if args.pair:
        pair_specs = []
        for pair_spec in args.pair:
            if ":" not in pair_spec:
                raise SystemExit(f"Invalid --pair argument {pair_spec!r}; expected A:B")
            name_a, name_b = [p.strip() for p in pair_spec.split(":", 1)]
            pair_specs.append((name_a, name_b))
    else:
        pair_specs = list(itertools.combinations(models, 2))
    for name_a, name_b in pair_specs:
        if name_a not in models or name_b not in models:
            raise SystemExit(f"Unknown model in pair {name_a}:{name_b}; loaded={sorted(models)}")

    summaries = {name: summarize_model_records(recs) for name, recs in sorted(models.items())}

    primary: list[dict[str, object]] = []
    secondary: list[dict[str, object]] = []
    for name_a, name_b in pair_specs:
        primary.append(
            compare_models(
                models[name_a],
                models[name_b],
                name_a=name_a,
                name_b=name_b,
                metric="trim_letter",
                B=args.bootstrap_b,
                seed=args.seed,
                require_single_sku=not allow_missing_gpu,
                strict_hardware_parity=not allow_mismatch,
                return_diffs=True,
            )
        )
        secondary.append(
            compare_models(
                models[name_a],
                models[name_b],
                name_a=name_a,
                name_b=name_b,
                metric="trim_raw",
                B=args.bootstrap_b,
                seed=args.seed,
                require_single_sku=not allow_missing_gpu,
                strict_hardware_parity=not allow_mismatch,
                return_diffs=False,
            )
        )

    family_size = args.family_size if args.family_size is not None else len(primary)
    primary_holm = holm_step_down(primary, family_size=family_size, alpha=args.alpha) if primary else []

    n_items = len(refs)
    n_books = len({str(r["book"]) for r in refs})
    payload = {
        "policy_notice": POLICY_NOTICE,
        "scorer": SCORER_ID,
        "metric": "trim_letter_cer",
        "n_items": n_items,
        "n_books": n_books,
        "per_model": summaries,
        "comparisons": primary_holm,
        "comparisons_secondary_trim_diplomatic_raw": secondary,
        "B": args.bootstrap_b,
        "seed": args.seed,
        "bootstrap_unit": "book",
        "p_rule": "inclusive_ties",
        "holm_family_size": family_size,
        "hardware_parity": parity_all,
        "hardware_override": allow_missing_gpu or allow_mismatch,
    }

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote comparison report to {out_path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Build the argparse tree with the `score` and `compare` subcommands and their flags.

    Called only by main(). Defaults for B and seed come from bootstrap.py, so the report's recorded
    values always match what the bootstrap actually used.
    """
    ap = argparse.ArgumentParser(description="CHURRO-Synthesis scorer (CPU only).")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_score = sub.add_parser("score", help="Score one model's predictions against references.")
    p_score.add_argument("--refs", required=True, help="Reference JSONL: {id, ref, book} (read-only).")
    p_score.add_argument("--preds", required=True, help="Prediction JSONL: {id, pred, native_xml?, gpu?, finish?} (read-only).")
    p_score.add_argument("--output", required=True, help="Scored JSONL output path.")
    p_score.add_argument("--gentle-min-reps", type=int, default=GENTLE_MIN_REPS)
    p_score.add_argument("--gentle-min-span", type=int, default=GENTLE_MIN_SPAN)
    p_score.set_defaults(func=score_cmd)

    p_cmp = sub.add_parser("compare", help="Compare several models with the paired whole-book bootstrap.")
    p_cmp.add_argument("--refs", required=True, help="Reference JSONL: {id, ref, book}.")
    p_cmp.add_argument("--preds", action="append", required=True, help="Prediction file as NAME=PATH (repeatable).")
    p_cmp.add_argument("--pair", action="append", default=[], help="Planned comparison A:B (negative diff = A better). Default: all pairs.")
    p_cmp.add_argument("--bootstrap-b", type=int, default=DEFAULT_B)
    p_cmp.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p_cmp.add_argument("--family-size", type=int, default=None, help="Holm family size M (defaults to number of pairs).")
    p_cmp.add_argument("--alpha", type=float, default=0.05)
    p_cmp.add_argument("--gentle-min-reps", type=int, default=GENTLE_MIN_REPS)
    p_cmp.add_argument("--gentle-min-span", type=int, default=GENTLE_MIN_SPAN)
    p_cmp.add_argument("--allow-hardware-mismatch", action="store_true", help="Do not fail on GPU SKU mismatch; stamped into the report.")
    p_cmp.add_argument("--allow-missing-gpu", action="store_true", help="Allow prediction rows without 'gpu'; stamped into the report.")
    p_cmp.add_argument("--output", required=True, help="Output report JSON path.")
    p_cmp.set_defaults(func=compare_cmd)
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point: parse argv, run the chosen subcommand, and turn input errors into exit code 2.

    Called by `python -m eval.cli` and by the tests. ValueError (including HardwareParityError and
    id mismatches) is printed to stderr as "error: ..." instead of a traceback. SystemExit from the
    argument checks propagates unchanged.
    """
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
