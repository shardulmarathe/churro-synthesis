"""Parser for CHURRO-3B native XML output, used when a prediction has `native_xml: true`.

Ported from PR #2 `canonical_eval/xml_parser.py` (commit 1936027), unchanged in behaviour. It fixes
four problems in the locked `churro-review/prep/eval_core.py:native_to_text()`:
1. Strips `<Metadata>...</Metadata>` before any fallback so truncated outputs never leak English
   metadata prose into OCR predictions.
2. Rescues trailing unclosed `<Line>...` text when generation hits `max_new_tokens` mid-line.
3. Strips complete XML tags (inlining `<Above>` text, dropping `<Gap/>` / `<Illegible/>`) and
   truncated trailing tags such as `<Gap reason="illegible" extent`.
4. Applies `html.unescape()` AFTER tag stripping so entities decode without a literal `&lt;...&gt;`
   being deleted as if it were XML.
"""
from __future__ import annotations

import html
import re

_METADATA_BLOCK_RE = re.compile(r"<Metadata\b[^>]*>.*?</Metadata>", re.IGNORECASE | re.DOTALL)
_UNCLOSED_METADATA_RE = re.compile(r"<Metadata\b[^>]*>.*$", re.IGNORECASE | re.DOTALL)
_PAGE_OR_LINE_RE = re.compile(r"<(?:Page|Body|Paragraph|Line)\b", re.IGNORECASE)
_CLOSED_LINE_RE = re.compile(r"<Line\b[^>]*>(.*?)</Line>", re.IGNORECASE | re.DOTALL)
_OPEN_LINE_RE = re.compile(r"<Line\b[^>]*>", re.IGNORECASE)
_COMPLETE_TAG_RE = re.compile(r"</?[A-Za-z!?][^>]*>")
_TRUNCATED_TRAILING_TAG_RE = re.compile(r"</?[A-Za-z!?][^>]*$")


def _clean_fragment(fragment: str) -> str:
    """Turn one `<Line>` body into plain text: strip complete and truncated tags, then unescape entities.

    Called for each closed `<Line>` and for the rescued unclosed tail in parse_churro_native_xml().
    Tags are removed before unescaping so a literal `&lt;nota&gt;` in the transcription survives.
    """
    no_tags = _COMPLETE_TAG_RE.sub("", fragment)
    no_trunc = _TRUNCATED_TRAILING_TAG_RE.sub("", no_tags)
    unescaped = html.unescape(no_trunc)
    return unescaped.strip()


def _clean_multiline_fallback(fragment: str) -> str:
    """Fallback text extraction when the output has no `<Line>` element at all.

    Replaces each tag with a newline instead of nothing, so separate body elements stay on separate
    lines. Used only by parse_churro_native_xml() for the "body_fallback" mode.
    """
    no_tags = _COMPLETE_TAG_RE.sub("\n", fragment)
    no_trunc = _TRUNCATED_TRAILING_TAG_RE.sub("", no_tags)
    unescaped = html.unescape(no_trunc)
    lines = [line.strip() for line in unescaped.splitlines() if line.strip()]
    return "\n".join(lines)


def parse_churro_native_xml(xml: str | None) -> tuple[str, str]:
    """Parse CHURRO-3B native XML output into plain diplomatic text plus a parse-mode label.

    Called by metrics.score_prediction() when a prediction is flagged `native_xml`. The returned
    mode is stored per item as `native_parse` and counted in the per-model summary, so truncation
    rates stay visible. Returns `(text, parse_mode)`; mode is one of: "lines",
    "lines_partial_unclosed", "unclosed_line", "truncated_metadata" (returns ""), "body_fallback",
    or "empty".
    GOTCHA: a generation truncated inside `<Metadata>` before any `<Page>`/`<Line>` returns "", so
    the item scores as a full deletion. That is intended: metadata prose must never be scored as
    transcription.
    """
    raw = xml or ""
    if not raw.strip():
        return "", "empty"

    # Remove complete <Metadata>...</Metadata> blocks first.
    without_meta = _METADATA_BLOCK_RE.sub("", raw)

    # If a <Metadata> tag opened and never closed:
    if re.search(r"<Metadata\b", without_meta, re.IGNORECASE):
        # Truncated inside <Metadata> before any document body started -> never leak prose.
        if not _PAGE_OR_LINE_RE.search(without_meta):
            return "", "truncated_metadata"
        without_meta = _UNCLOSED_METADATA_RE.sub("", without_meta)

    closed_matches = list(_CLOSED_LINE_RE.finditer(without_meta))
    tail_start = closed_matches[-1].end() if closed_matches else 0
    tail = without_meta[tail_start:]

    unclosed_match = _OPEN_LINE_RE.search(tail)
    extracted: list[str] = []

    for m in closed_matches:
        cleaned = _clean_fragment(m.group(1))
        if cleaned:
            extracted.append(cleaned)

    has_unclosed = unclosed_match is not None
    if has_unclosed:
        unclosed_body = tail[unclosed_match.end() :]
        cleaned_tail = _clean_fragment(unclosed_body)
        if cleaned_tail:
            extracted.append(cleaned_tail)

    if closed_matches and has_unclosed:
        mode = "lines_partial_unclosed"
    elif closed_matches:
        mode = "lines"
    elif has_unclosed:
        mode = "unclosed_line"
    else:
        fallback = _clean_multiline_fallback(without_meta)
        if not fallback:
            return "", "empty"
        return fallback, "body_fallback"

    if not extracted:
        return "", "empty"
    return "\n".join(extracted), mode
