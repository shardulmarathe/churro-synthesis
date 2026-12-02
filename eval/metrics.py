"""Canonical letter/diplomatic/skeleton CER and the gentle loop trimmer (stdlib only).

Ported from PR #2 `canonical_eval/metrics.py` (commit 1936027). The metric definition is unchanged;
only the I/O around it (see cli.py) follows docs/CONTRACTS.md section 4.
- Primary: micro trimmed letter CER (gentle trim N=4, span=64; base-letter fold)
- Secondary: untrimmed letter CER, trimmed & untrimmed diplomatic raw CER, trimmed & untrimmed skeleton CER.
"""
from __future__ import annotations

import re
import unicodedata
from typing import Optional

from .xml_parser import parse_churro_native_xml

try:
    import editdistance as _editdistance
except ImportError:
    _editdistance = None

GENTLE_MIN_REPS = 4
GENTLE_MIN_SPAN = 64

_GAP_RE = re.compile(r"\[\.\.\.\d+\.\.\.\]")
_ANY_GAP_RE = re.compile(r"\[\.\.\.[^\]]*\]")
_TOKEN_RE = re.compile(r"\[\.\.\.\d+\.\.\.\]|\S+|\s+")
_PUNCT_UNIT = set(".[](){},:;!?\"'`-—–/\\| \t\n")

# Verbatim medieval glyph fold from OCR-JIT/common.py (_SIGNS).
_SIGNS = str.maketrans(
    {
        "ꝑ": "p",
        "ꝓ": "p",
        "ꝕ": "p",
        "ꝗ": "q",
        "ꝙ": "q",
        "ꝛ": "r",
        "ꝝ": "r",
        "ꝵ": "r",
        "ꝺ": "d",
        "ꝼ": "f",
        "ſ": "s",
        "ẜ": "s",
        "ẝ": "s",
        "ı": "i",
        "ȷ": "j",
        "ꝉ": "l",
        "ꝁ": "k",
        "ꝃ": "k",
        "ꝟ": "v",
        "ꝩ": "v",
        "ꜧ": "h",
    }
)


def levenshtein(a: str, b: str) -> int:
    """Exact Levenshtein edit distance between two strings.

    Every CER numerator goes through here, so it must be exact. Uses the C `editdistance`
    package when installed, otherwise the pure-Python DP below, which returns identical values.
    GOTCHA: the pure-Python fallback is O(len(a) * len(b)) in interpreted code; on whole-page
    strings it is slow. Install `editdistance` for large runs. It does not change the numbers.
    """
    if _editdistance is not None:
        return int(_editdistance.eval(a, b))
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost))
        prev = cur
    return prev[-1]


def _norm_common(s: str) -> str:
    """NFC-normalize and strip each line's edges and collapse runs of spaces/tabs inside it.

    Shared normalizer behind skel_text(); drops blank lines so line structure is preserved.
    Called only by skel_text(), so a change here moves the skeleton CER and nothing else.
    """
    s = unicodedata.normalize("NFC", s or "")
    return "\n".join(re.sub(r"[ \t]+", " ", line).strip() for line in s.strip().split("\n") if line.strip())


def norm_diplomatic(s: str) -> str:
    """Diplomatic raw normalization: NFC, declared gaps removed, horizontal whitespace collapsed.

    Input to the diplomatic raw CER (`raw_d / raw_n`). Used by _pair_metrics() on both the
    reference and the prediction, so both sides always see the same normalization.
    GOTCHA: `[...]` gap markers are removed here, not counted as characters. A prediction that
    writes a gap marker is therefore not penalised for it, and neither is the reference.
    """
    s = unicodedata.normalize("NFC", _ANY_GAP_RE.sub("", s or ""))
    return "\n".join(" ".join(line.split()) for line in s.split("\n") if line.strip())


def skel(token: str) -> str:
    """Base-letter skeleton of one token: combining marks dropped, medieval signs folded, `[a-z]` only.

    Building block for skel_text() and letters(). Applies the `_SIGNS` fold, lowercases, and maps
    v->u and j->i, so the letter metric is insensitive to u/v and i/j spelling variation.
    GOTCHA: `{...}` expansions are deleted before folding, so an expansion never counts as letters.
    """
    t = re.sub(r"\{[^}]*\}", "", token or "")
    t = "".join(ch for ch in unicodedata.normalize("NFD", t) if not unicodedata.combining(ch))
    t = t.translate(_SIGNS).lower().replace("v", "u").replace("j", "i")
    return re.sub(r"[^a-z]", "", t)


def skel_text(text: str) -> str:
    """Skeleton text with word and line breaks preserved, for the skeleton CER.

    Maps every word through skel() and keeps line structure, so the skeleton Levenshtein sees
    word boundaries. Used only by _pair_metrics() for the secondary skeleton CER.
    """
    t = _ANY_GAP_RE.sub(" ", text or "")
    return "\n".join(
        " ".join(w for w in (skel(x) for x in line.split()) if w)
        for line in _norm_common(t).split("\n")
    )


def letters(text: str) -> str:
    """Concatenated base letters of a text: the unit the primary letter CER counts.

    Maps `&` and `⁊` to `et`, drops declared gaps, then concatenates skel() of each word with no
    spaces. Used by _pair_metrics() on reference and prediction, so the primary metric's
    denominator `letter_n` is `len(letters(ref))`.
    GOTCHA: word boundaries are discarded, so "pater noster" and "paternoster" score as equal.
    """
    s = _ANY_GAP_RE.sub(" ", (text or "").replace("&", "et").replace("⁊", "et"))
    return "".join(skel(w) for w in s.split())


def _is_boring_unit(unit: str) -> bool:
    """True if a candidate repeat unit is pure whitespace, punctuation or digits (too short to be a loop).

    Used by the trimmer to skip units such as "--" or "1 " that repeat legitimately in layout text.
    Called only from the two _earliest_gentle_*_cycle() searches; a False negative turns a real
    repeat-of-punctuation into a trim candidate, so keep the punctuation set in step with _PUNCT_UNIT.
    """
    if not unit or unit.isspace():
        return True
    if all(ch in _PUNCT_UNIT or ch.isdigit() for ch in unit) and len(unit) < 8:
        return True
    return False


def _rewind_restart(text: str, cycle_start: int) -> int:
    """Move a detected loop start back to where the loop's first copy actually began.

    The cycle search can fire a few characters late; this searches the 160 chars before the
    cycle for the head of the text and returns the earlier cut point if it finds one. Called from
    gentle_trim() only when rewind=True.
    """
    if cycle_start < 32:
        return cycle_start
    window_start = max(16, cycle_start - 160)
    chunk = text[window_start:cycle_start]
    head = text[: min(24, max(8, cycle_start // 4))]
    for n in range(len(head), 7, -1):
        needle = text[:n]
        pos = chunk.rfind(needle)
        if pos >= 0:
            return window_start + pos
    return cycle_start


def _earliest_gentle_char_cycle(
    text: str,
    min_reps: int,
    min_span: int,
    max_n: int = 80,
) -> Optional[tuple[int, int]]:
    """Find the earliest character-level repeat unit of 1..max_n chars that repeats at least min_reps times.

    Returns (keep, start): keep is the cut point after the first copy, start is where the loop
    begins. Called by gentle_trim(), which picks the earliest of this and the token-level result.
    A unit must repeat for at least min_span characters in total, so short legitimate repeats
    are left alone.
    """
    n_text = len(text)
    if n_text < min_span or min_reps < 2:
        return None
    best_start = None
    best_keep = None
    upper = min(max_n, max(1, n_text // min_reps))
    for n in range(1, upper + 1):
        need = max(min_reps, (min_span + n - 1) // n)
        if n * need > n_text:
            continue
        i = 0
        limit = n_text - n * need
        while i <= limit:
            unit = text[i : i + n]
            if _is_boring_unit(unit):
                i += 1
                continue
            reps = 1
            j = i + n
            while j + n <= n_text and text[j : j + n] == unit:
                reps += 1
                j += n
            if reps >= need:
                keep = i + n
                if best_start is None or i < best_start or (i == best_start and keep < best_keep):
                    best_start, best_keep = i, keep
                i = j
            else:
                i += 1
        if best_start == 0:
            break
    if best_keep is None:
        return None
    return best_keep, best_start


def _earliest_gentle_token_cycle(
    text: str,
    min_reps: int,
    min_span: int,
) -> Optional[tuple[int, int]]:
    """Token-level counterpart of _earliest_gentle_char_cycle(): repeats of up to 40 whitespace-delimited tokens.

    Catches loops of whole words that the character search can miss at a word boundary. Returns
    (keep, start) in character offsets so gentle_trim() can compare it with the char result.
    Gap markers `[...n...]` count as tokens and are never treated as boring.
    """
    toks = _TOKEN_RE.findall(text)
    n_tok = len(toks)
    if n_tok < min_reps * 2:
        return None
    offs = [0]
    for t in toks:
        offs.append(offs[-1] + len(t))
    best_start = None
    best_keep = None
    for n in range(1, min(40, n_tok // min_reps) + 1):
        i = 0
        while i + min_reps * n <= n_tok:
            unit = toks[i : i + n]
            joined = "".join(unit)
            has_gap = any(_GAP_RE.fullmatch(t) for t in unit)
            if not has_gap and (_is_boring_unit(joined) or len(joined.strip()) < 4):
                i += 1
                continue
            reps = 1
            j = i + n
            while j + n <= n_tok and toks[j : j + n] == unit:
                reps += 1
                j += n
            span = len(joined) * reps
            if reps >= min_reps and span >= min_span:
                keep = offs[i + n]
                if best_start is None or offs[i] < best_start or (offs[i] == best_start and keep < best_keep):
                    best_start, best_keep = offs[i], keep
                i = j
            else:
                i += 1
    if best_keep is None:
        return None
    return best_keep, best_start


def gentle_trim(
    text: str,
    min_reps: int = GENTLE_MIN_REPS,
    min_span: int = GENTLE_MIN_SPAN,
    rewind: bool = True,
) -> str:
    """Cut a prediction at the start of a runaway repetition loop; return it unchanged otherwise.

    Applied to the PREDICTION only, never the reference, so a loop costs the model its tail
    rather than inflating the denominator. Takes the earlier of the char and token loop results,
    optionally rewinds, and keeps one copy of the loop. Called by score_prediction().
    GOTCHA: text shorter than min_span (64 chars) is never trimmed, so a short repeated phrase is
    always scored as written. This is deliberate and is what the N=4 / span=64 thresholds encode.
    """
    if not text or len(text) < min_span:
        return text
    cands = []
    ch = _earliest_gentle_char_cycle(text, min_reps=min_reps, min_span=min_span)
    if ch:
        cands.append(ch)
    tk = _earliest_gentle_token_cycle(text, min_reps=min_reps, min_span=min_span)
    if tk:
        cands.append(tk)
    if not cands:
        return text
    keep, start = min(cands, key=lambda p: (p[1], p[0]))
    if rewind:
        rewound = _rewind_restart(text, start)
        if rewound < start:
            keep = rewound
    trimmed = text[:keep]
    return trimmed.rstrip() if trimmed else trimmed


def _pair_metrics(pred: str, ref: str) -> dict[str, float | int]:
    """Compute raw, skeleton and letter edit distances and their denominators for one prediction/reference pair.

    Returns the CER ratios plus the integer numerators (`*_d`) and denominators (`*_n`) that the
    micro aggregation sums over. Called twice by score_prediction(): once on the untrimmed
    prediction and once on the trimmed one.
    """
    ref_raw, pred_raw = norm_diplomatic(ref), norm_diplomatic(pred)
    ref_skel, pred_skel = skel_text(ref), skel_text(pred)
    ref_let, pred_let = letters(ref), letters(pred)

    raw_d, raw_n = levenshtein(pred_raw, ref_raw), max(1, len(ref_raw))
    skel_d, skel_n = levenshtein(pred_skel, ref_skel), max(1, len(ref_skel))
    let_d, let_n = levenshtein(pred_let, ref_let), max(1, len(ref_let))
    return {
        "raw_cer": raw_d / raw_n,
        "raw_d": raw_d,
        "raw_n": raw_n,
        "skel_cer": skel_d / skel_n,
        "skel_d": skel_d,
        "skel_n": skel_n,
        "letter_cer": let_d / let_n,
        "letter_d": let_d,
        "letter_n": let_n,
    }


def score_prediction(
    pred_text: str,
    ref_text: str,
    *,
    is_native_xml: bool = False,
    gentle_min_reps: int = GENTLE_MIN_REPS,
    gentle_min_span: int = GENTLE_MIN_SPAN,
) -> dict[str, object]:
    """Score one item: extract text (parsing CHURRO native XML if flagged), trim, and compute all metrics.

    This is the per-item unit that score_records() in cli.py calls for every (reference, prediction)
    pair, and its `trim_letter_d` / `trim_letter_n` fields are what the bootstrap aggregates. Returns
    both untrimmed and trimmed metric blocks, plus the trimmed flag and the native parse mode.
    Calls parse_churro_native_xml() from xml_parser.py only when is_native_xml is True.
    """
    ref = ref_text or ""
    native_parse: Optional[str] = None
    if is_native_xml:
        pred_raw, native_parse = parse_churro_native_xml(pred_text)
    else:
        pred_raw = pred_text or ""

    pred_trim = gentle_trim(pred_raw, min_reps=gentle_min_reps, min_span=gentle_min_span)
    untrimmed = _pair_metrics(pred_raw, ref)
    trimmed = _pair_metrics(pred_trim, ref)

    rec: dict[str, object] = {
        "ref": ref,
        "pred_raw": pred_raw,
        "pred_trim": pred_trim,
        "trimmed": bool(pred_trim != pred_raw),
        "gentle_min_reps": gentle_min_reps,
        "gentle_min_span": gentle_min_span,
        "ref_len": len(ref),
        "pred_len": len(pred_raw),
        "trim_pred_len": len(pred_trim),
        # Untrimmed metrics
        "letter_cer": untrimmed["letter_cer"],
        "letter_d": untrimmed["letter_d"],
        "letter_n": untrimmed["letter_n"],
        "raw_cer": untrimmed["raw_cer"],
        "raw_d": untrimmed["raw_d"],
        "raw_n": untrimmed["raw_n"],
        "skel_cer": untrimmed["skel_cer"],
        "skel_d": untrimmed["skel_d"],
        "skel_n": untrimmed["skel_n"],
        # Gentle-trimmed metrics (including trimmed diplomatic raw CER)
        "trim_letter_cer": trimmed["letter_cer"],
        "trim_letter_d": trimmed["letter_d"],
        "trim_letter_n": trimmed["letter_n"],
        "trim_raw_cer": trimmed["raw_cer"],
        "trim_raw_d": trimmed["raw_d"],
        "trim_raw_n": trimmed["raw_n"],
        "trim_skel_cer": trimmed["skel_cer"],
        "trim_skel_d": trimmed["skel_d"],
        "trim_skel_n": trimmed["skel_n"],
    }
    if is_native_xml:
        rec["native_xml"] = pred_text or ""
        rec["native_parse"] = native_parse
    return rec
