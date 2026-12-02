"""Paired whole-book bootstrap, Holm step-down, and single-GPU-SKU parity check.

Ported from PR #2 `canonical_eval/bootstrap.py` (commit 1936027). Differences from PR #2, per
docs/CONTRACTS.md section 4: the bootstrap cluster is the reference `book` field (not a
manuscript_id/group fallback chain), and per-cluster output is named `per_book`.
- Inclusive two-sided p-value (`<= 0` / `>= 0`), so ties are never excluded.
- Holm step-down stops computing `ci_holm` once it stops rejecting.
- Compared runs must share one GPU SKU unless explicitly overridden.
"""
from __future__ import annotations

from collections import Counter
from typing import Mapping, Optional, Sequence

import numpy as np

DEFAULT_SEED = 20261128
DEFAULT_B = 10_000


class HardwareParityError(ValueError):
    """Raised when compared runs mix GPU SKUs, miss GPU metadata, or differ in runtime stack.

    Subclasses ValueError so cli.main() can report it as an ordinary input error with exit code 2.
    """


def _r6(val: float) -> float:
    """Round a float to six decimals so the JSON report is stable across platforms.

    Used for every reported ratio and CI bound. Pure helper; called only from this module.
    """
    return float(round(float(val), 6))


def _micro_cer(recs: Sequence[Mapping[str, object]], d_key: str, n_key: str) -> float:
    """Micro CER: sum of edit distances divided by the sum of reference lengths over all records.

    This is the aggregation the contract mandates (not a mean of per-item CERs). Called by
    summarize_model_records() once per reported metric. Empty denominators are clamped to 1.
    """
    total_d = sum(int(r[d_key]) for r in recs)
    total_n = sum(int(r[n_key]) for r in recs)
    return float(total_d / max(1, total_n))


def verify_hardware_parity(
    records_by_model: Mapping[str, Sequence[Mapping[str, object]]],
    *,
    require_single_sku: bool = True,
    strict: bool = True,
) -> dict[str, object]:
    """Check that every compared model ran on ONE identical pinned GPU SKU (and stack, where logged).

    Called by compare_models() for each pair and by cli.compare for the full model set. The
    report stamps `hardware_parity_ok`; with strict=True a failure raises HardwareParityError
    instead. Records without `gpu` fail when require_single_sku is True.
    GOTCHA: the stack fields (torch/transformers/peft/platform) are checked only if the prediction
    rows carry them. The contract's prediction schema does not require them, so they are normally
    absent and only the GPU check is active.
    """
    issues: list[str] = []
    per_model_gpus: dict[str, list[str]] = {}
    per_model_stacks: dict[str, dict[str, list[str]]] = {}
    all_gpus: set[str] = set()
    stack_fields = ("torch_version", "transformers_version", "peft_version", "platform")

    for model_name in sorted(records_by_model):
        recs = records_by_model[model_name]
        if not recs:
            issues.append(f"model '{model_name}' has zero records")
            per_model_gpus[model_name] = []
            continue

        gpus = sorted({str(r.get("gpu") or "").strip() for r in recs if str(r.get("gpu") or "").strip()})
        missing_gpu_count = sum(1 for r in recs if not str(r.get("gpu") or "").strip())
        per_model_gpus[model_name] = gpus
        all_gpus.update(gpus)

        if require_single_sku and missing_gpu_count > 0:
            issues.append(f"model '{model_name}' is missing 'gpu' metadata on {missing_gpu_count}/{len(recs)} records")
        if len(gpus) > 1:
            issues.append(f"model '{model_name}' mixed multiple GPU SKUs within one run: {gpus}")

        model_stack: dict[str, list[str]] = {}
        for field in stack_fields:
            vals = sorted({str(r.get(field) or "").strip() for r in recs if str(r.get(field) or "").strip()})
            if vals:
                model_stack[field] = vals
                if len(vals) > 1:
                    issues.append(f"model '{model_name}' mixed multiple '{field}' values: {vals}")
        if model_stack:
            per_model_stacks[model_name] = model_stack

    if len(all_gpus) > 1:
        issues.append(
            "compared models used different GPU SKUs (must pin ONE single GPU SKU): "
            + ", ".join(f"{m}={per_model_gpus[m]}" for m in sorted(per_model_gpus))
        )

    for field in stack_fields:
        vals_across = sorted(
            {
                v
                for m_stack in per_model_stacks.values()
                for v in m_stack.get(field, [])
            }
        )
        if len(vals_across) > 1:
            issues.append(f"compared models differ on '{field}': {vals_across}")

    ok = len(issues) == 0
    report = {
        "hardware_parity_ok": ok,
        "require_single_sku": require_single_sku,
        "common_gpu_sku": next(iter(all_gpus)) if len(all_gpus) == 1 and ok else None,
        "per_model_gpus": per_model_gpus,
        "per_model_stacks": per_model_stacks,
        "issues": issues,
    }
    if strict and not ok:
        raise HardwareParityError("Hardware/platform parity check failed: " + "; ".join(issues))
    return report


def summarize_model_records(recs: Sequence[Mapping[str, object]]) -> dict[str, object]:
    """Per-model summary block of the report: micro CERs (trimmed and untrimmed), length caps, GPU info.

    Called by cli.score and cli.compare, one call per model; the result is the `per_model[name]`
    entry the contract requires. Reports trimmed and untrimmed diplomatic raw CER side by side, so
    the effect of the trimmer is always visible. Raises ValueError on an empty list.
    """
    if not recs:
        raise ValueError("Cannot summarize empty record list")

    gpus = sorted({str(r.get("gpu") or "").strip() for r in recs if str(r.get("gpu") or "").strip()})
    missing_gpu = sum(1 for r in recs if not str(r.get("gpu") or "").strip())
    length_cap_count = sum(1 for r in recs if r.get("finish") == "length")
    trimmed_count = sum(1 for r in recs if bool(r.get("trimmed")))
    native_parse_counts = dict(sorted(Counter(str(r["native_parse"]) for r in recs if "native_parse" in r).items()))

    return {
        "n_items": len(recs),
        "trim_letter_cer": _r6(_micro_cer(recs, "trim_letter_d", "trim_letter_n")),
        "untrimmed_letter_cer": _r6(_micro_cer(recs, "letter_d", "letter_n")),
        "trim_diplomatic_raw_cer": _r6(_micro_cer(recs, "trim_raw_d", "trim_raw_n")),
        "untrimmed_diplomatic_raw_cer": _r6(_micro_cer(recs, "raw_d", "raw_n")),
        "trim_skel_cer": _r6(_micro_cer(recs, "trim_skel_d", "trim_skel_n")),
        "untrimmed_skel_cer": _r6(_micro_cer(recs, "skel_d", "skel_n")),
        "trim_letter_d": int(sum(int(r["trim_letter_d"]) for r in recs)),
        "trim_letter_n": int(sum(int(r["trim_letter_n"]) for r in recs)),
        "trim_raw_d": int(sum(int(r["trim_raw_d"]) for r in recs)),
        "trim_raw_n": int(sum(int(r["trim_raw_n"]) for r in recs)),
        "length_cap_count": int(length_cap_count),
        "length_cap_rate": _r6(length_cap_count / len(recs)),
        "trimmed_count": int(trimmed_count),
        "gpu_skus": gpus,
        "missing_gpu_count": int(missing_gpu),
        "single_gpu_sku_ok": bool(len(gpus) == 1 and missing_gpu == 0),
        "native_parse_counts": native_parse_counts,
    }


def cluster_bootstrap(
    d_a: Sequence[float],
    d_b: Sequence[float],
    n: Sequence[float],
    clusters: Sequence[str],
    *,
    B: int = DEFAULT_B,
    seed: int = DEFAULT_SEED,
    return_diffs: bool = False,
) -> dict[str, object]:
    """Paired cluster bootstrap of the micro CER difference `CER(A) - CER(B)`, resampling whole clusters.

    Called by compare_models() with one cluster per book. Each resample draws n_clusters clusters
    with replacement and recomputes the micro ratio from the drawn clusters' sums, so a book that
    carries the difference moves the whole interval. Negative `diff` means A has lower (better) CER.
    Returns the CI, inclusive two-sided p, tie fraction and a per-book breakdown.
    GOTCHA: with few books (3 in the fixtures) the bootstrap distribution is coarse and the p-value
    can only take a handful of values. Report the book count next to any p-value.
    """
    arr_a = np.asarray(d_a, dtype=np.float64)
    arr_b = np.asarray(d_b, dtype=np.float64)
    arr_n = np.asarray(n, dtype=np.float64)
    if not (len(arr_a) == len(arr_b) == len(arr_n) == len(clusters)):
        raise ValueError("Input vectors d_a, d_b, n, and clusters must have equal length")
    if len(arr_n) == 0:
        raise ValueError("Cannot bootstrap zero items")
    if any(c is None or str(c).strip() == "" for c in clusters):
        raise ValueError("All items must have a non-empty cluster/book identifier")
    if arr_n.sum() <= 0:
        raise ValueError("Total denominator sum(n) must be positive")

    cluster_strs = [str(c) for c in clusters]
    unique_clusters = sorted(set(cluster_strs))
    c_index = {c: idx for idx, c in enumerate(unique_clusters)}
    idx_arr = np.array([c_index[c] for c in cluster_strs], dtype=np.int64)
    n_clusters = len(unique_clusters)

    g_a = np.bincount(idx_arr, weights=arr_a, minlength=n_clusters)
    g_b = np.bincount(idx_arr, weights=arr_b, minlength=n_clusters)
    g_n = np.bincount(idx_arr, weights=arr_n, minlength=n_clusters)
    if np.any(g_n <= 0):
        zero_clusters = [unique_clusters[i] for i in range(n_clusters) if g_n[i] <= 0]
        raise ValueError(f"Clusters with zero denominator n are invalid: {zero_clusters[:5]}")

    rng = np.random.default_rng(seed)
    draws = rng.integers(0, n_clusters, size=(int(B), n_clusters))
    sampled_n = g_n[draws].sum(axis=1)
    diffs = (g_a[draws].sum(axis=1) - g_b[draws].sum(axis=1)) / sampled_n

    point_cer_a = float(arr_a.sum() / arr_n.sum())
    point_cer_b = float(arr_b.sum() / arr_n.sum())
    point_diff = point_cer_a - point_cer_b

    lo, hi = np.percentile(diffs, [2.5, 97.5])
    # Inclusive two-sided bootstrap p-value: ties are counted on both sides.
    p_le = float((diffs <= 0.0).mean())
    p_ge = float((diffs >= 0.0).mean())
    p_two_sided = float(min(1.0, 2.0 * min(p_le, p_ge)))

    per_book: dict[str, dict[str, object]] = {}
    book_items: dict[str, int] = Counter(cluster_strs)
    for i, cname in enumerate(unique_clusters):
        ca = float(g_a[i] / g_n[i])
        cb = float(g_b[i] / g_n[i])
        per_book[cname] = {
            "n_items": int(book_items[cname]),
            "denom_n": float(g_n[i]),
            "cer_a": _r6(ca),
            "cer_b": _r6(cb),
            "diff_a_minus_b": _r6(ca - cb),
        }

    loo_gap: dict[str, float] = {}
    if n_clusters > 1:
        total_a = float(g_a.sum())
        total_b = float(g_b.sum())
        total_n = float(g_n.sum())
        for i, cname in enumerate(unique_clusters):
            rem_n = total_n - float(g_n[i])
            if rem_n > 0:
                loo_gap[cname] = _r6(((total_a - float(g_a[i])) - (total_b - float(g_b[i]))) / rem_n)

    out: dict[str, object] = {
        "n_items": int(len(arr_n)),
        "n_books": int(n_clusters),
        "denom_n": float(arr_n.sum()),
        "B": int(B),
        "seed": int(seed),
        "point_cer_a": _r6(point_cer_a),
        "point_cer_b": _r6(point_cer_b),
        "diff": _r6(point_diff),
        "boot_mean_diff": _r6(float(diffs.mean())),
        "ci95": [_r6(float(lo)), _r6(float(hi))],
        "ci_excludes_zero": bool(lo > 0.0 or hi < 0.0),
        "p_two_sided": _r6(p_two_sided),
        "frac_a_better": _r6(float((diffs < 0.0).mean())),
        "frac_b_better": _r6(float((diffs > 0.0).mean())),
        "frac_tie": _r6(float((diffs == 0.0).mean())),
        "n_books_a_better": int(sum(1 for v in per_book.values() if float(v["diff_a_minus_b"]) < 0.0)),
        "n_books_b_better": int(sum(1 for v in per_book.values() if float(v["diff_a_minus_b"]) > 0.0)),
        "n_books_tie": int(sum(1 for v in per_book.values() if float(v["diff_a_minus_b"]) == 0.0)),
        "per_book": per_book,
        "loo_gap": loo_gap,
    }
    if return_diffs:
        out["_diffs"] = diffs
    return out


def holm_step_down(
    comparisons: Sequence[dict[str, object]],
    *,
    family_size: Optional[int] = None,
    alpha: float = 0.05,
) -> list[dict[str, object]]:
    """Holm-Bonferroni step-down across the planned comparisons; stops computing CIs at the first non-rejection.

    Called by cli.compare on the primary (trim_letter) comparisons. Each comparison's `_diffs` array
    is consumed here and removed from the output. Once a hypothesis fails to reject, every later
    one gets `ci_holm = None` and status "skipped_after_holm_stop".
    GOTCHA: family_size defaults to the number of comparisons passed in. Pass a larger value if the
    family was planned bigger than what was run, or the correction is too lenient.
    """
    m = int(family_size) if family_size is not None else len(comparisons)
    if m < len(comparisons):
        raise ValueError(f"family_size ({m}) cannot be smaller than len(comparisons) ({len(comparisons)})")

    results = [dict(c) for c in comparisons]
    order = sorted(range(len(results)), key=lambda idx: (float(results[idx]["p_two_sided"]), idx))

    prev_p_holm = 0.0
    stopped = False
    for rank, idx in enumerate(order):
        comp = results[idx]
        mult = m - rank
        p_raw = float(comp["p_two_sided"])
        p_holm = max(prev_p_holm, min(1.0, p_raw * mult))
        prev_p_holm = p_holm
        comp["holm_rank"] = rank + 1
        comp["holm_multiplier"] = mult
        comp["p_holm"] = _r6(p_holm)

        diffs = comp.pop("_diffs", None)
        if not stopped:
            alpha_step = alpha / mult
            rejected = bool(p_raw * mult < alpha)
            comp["rejected_holm"] = rejected
            comp["ci_holm_tested"] = True
            comp["ci_holm_alpha"] = _r6(alpha_step)
            if diffs is not None:
                lo, hi = np.percentile(diffs, [100.0 * alpha_step / 2.0, 100.0 * (1.0 - alpha_step / 2.0)])
                comp["ci_holm"] = [_r6(float(lo)), _r6(float(hi))]
            else:
                comp["ci_holm"] = None
            comp["ci_holm_status"] = "tested_rejected" if rejected else "tested_not_rejected"
            if not rejected:
                stopped = True
        else:
            comp["rejected_holm"] = False
            comp["ci_holm_tested"] = False
            comp["ci_holm_alpha"] = None
            comp["ci_holm"] = None
            comp["ci_holm_status"] = "skipped_after_holm_stop"

    return results


def _book_key(rec: Mapping[str, object]) -> str:
    """Return the bootstrap cluster of a scored record: its `book` field, required and non-empty.

    Called by compare_models() for every item. The contract makes `book` the only cluster, so
    there is no fallback to other fields; a missing book is an error, not a silent regrouping.
    """
    val = rec.get("book")
    if val is None or not str(val).strip():
        raise ValueError(f"Record {rec.get('id')!r} lacks a non-empty 'book' (the bootstrap cluster)")
    return str(val).strip()


def compare_models(
    records_a: Sequence[Mapping[str, object]],
    records_b: Sequence[Mapping[str, object]],
    *,
    name_a: str = "A",
    name_b: str = "B",
    metric: str = "trim_letter",
    B: int = DEFAULT_B,
    seed: int = DEFAULT_SEED,
    require_single_sku: bool = True,
    strict_hardware_parity: bool = True,
    return_diffs: bool = False,
) -> dict[str, object]:
    """Join two models' scored records by id, check they describe the same items, and run the book bootstrap.

    Called by cli.compare once per planned pair. Raises ValueError on duplicate ids, id-set
    mismatch, differing reference text, denominators, or books, so a join bug cannot silently
    produce a number. Hardware parity is checked for the pair before bootstrapping.
    GOTCHA: `metric` picks which `*_d` / `*_n` fields are compared. Only "trim_letter" is the
    primary metric; "trim_raw" is the secondary diplomatic raw CER.
    """
    d_key = f"{metric}_d"
    n_key = f"{metric}_n"

    map_a = {str(r["id"]): r for r in records_a}
    map_b = {str(r["id"]): r for r in records_b}
    if len(map_a) != len(records_a):
        raise ValueError(f"Duplicate item IDs in model '{name_a}'")
    if len(map_b) != len(records_b):
        raise ValueError(f"Duplicate item IDs in model '{name_b}'")
    if set(map_a) != set(map_b):
        only_a = sorted(set(map_a) - set(map_b))[:5]
        only_b = sorted(set(map_b) - set(map_a))[:5]
        raise ValueError(f"Item ID mismatch between '{name_a}' and '{name_b}': only_a={only_a}, only_b={only_b}")

    parity = verify_hardware_parity(
        {name_a: records_a, name_b: records_b},
        require_single_sku=require_single_sku,
        strict=strict_hardware_parity,
    )

    ids = sorted(map_a)
    d_a: list[float] = []
    d_b: list[float] = []
    n_vec: list[float] = []
    clusters: list[str] = []

    for item_id in ids:
        ra, rb = map_a[item_id], map_b[item_id]
        if ra.get("ref") != rb.get("ref"):
            raise ValueError(f"Reference text mismatch on item '{item_id}' between '{name_a}' and '{name_b}'")
        if int(ra[n_key]) != int(rb[n_key]):
            raise ValueError(f"Denominator '{n_key}' mismatch on item '{item_id}': {ra[n_key]} vs {rb[n_key]}")
        ca, cb = _book_key(ra), _book_key(rb)
        if ca != cb:
            raise ValueError(f"Book mismatch on item '{item_id}': {ca!r} vs {cb!r}")
        d_a.append(float(ra[d_key]))
        d_b.append(float(rb[d_key]))
        n_vec.append(float(ra[n_key]))
        clusters.append(ca)

    boot = cluster_bootstrap(d_a, d_b, n_vec, clusters, B=B, seed=seed, return_diffs=return_diffs)
    return {
        # GOTCHA: names go AFTER **boot. boot carries "B" = the number of bootstrap replicates, which
        # overwrote the model name and printed "synth vs 10000" (found on run1, 2026-12-01; the same
        # ordering is in PR #2's canonical_eval). The replicate count stays available as "bootstrap_B".
        **boot,
        "bootstrap_B": boot["B"],
        "A": name_a,
        "B": name_b,
        "metric": metric,
        "hardware_parity": parity,
    }
