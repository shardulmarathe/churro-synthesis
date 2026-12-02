"""Unit tests for the CHURRO-Synthesis scorer: ported PR #2 tests plus known-answer, book-bootstrap, join and trimmer checks.

Run from the worktree root with the repo venv: `./.venv/bin/python -I -m unittest discover -s eval/tests -v`.
`-I` drops the cwd from sys.path, so this file inserts the repo root itself. Nothing here uses the
network, a GPU, or an external package other than numpy.
"""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval import (  # noqa: E402
    POLICY_NOTICE,
    HardwareParityError,
    cluster_bootstrap,
    compare_models,
    gentle_trim,
    holm_step_down,
    letters,
    levenshtein,
    norm_diplomatic,
    parse_churro_native_xml,
    score_prediction,
    skel,
    summarize_model_records,
    verify_hardware_parity,
)
from eval.cli import join_refs_preds, main as cli_main  # noqa: E402

FIXTURES = REPO_ROOT / "eval" / "fixtures"


def _rec(item_id: str, book: str, d: int, n: int, ref: str = "x") -> dict[str, object]:
    """Build a minimal scored record with trim_letter fields, for bootstrap-level tests.

    Stands in for the output of score_records(); only the keys compare_models() reads are set.
    Used by the book-bootstrap and id-mismatch tests below.
    """
    return {"id": item_id, "book": book, "ref": ref, "gpu": "G", "trim_letter_d": d, "trim_letter_n": n}


class TestXmlParser(unittest.TestCase):
    """Native CHURRO XML parsing, ported from PR #2 (truncation, metadata leakage, entities)."""

    def test_truncated_unclosed_line_does_not_leak_metadata_or_partial_tag(self) -> None:
        """An unclosed <Line> is rescued and no metadata prose or partial tag leaks into the text."""
        xml = (
            '<HistoricalDocument xmlns="http://example.com/historicaldocument">\n'
            "  <Metadata>\n"
            "    <Language>Latin</Language>\n"
            "    <WritingDirection>ltr</WritingDirection>\n"
            "    <PhysicalDescription>Parchment, single folio fragment.</PhysicalDescription>\n"
            "    <Description>Fragment of a Latin text, likely legal.</Description>\n"
            "    <Script>Latin</Script>\n"
            "  </Metadata>\n"
            "  <Page>\n"
            "    <Body>\n"
            "      <Paragraph>\n"
            '        <Line>Sit p<Illegible reason="faded" extent="ca. 1 char"/>m'
            '<Illegible reason="faded" extent="ca. 1 char"/\n'
        )
        text, mode = parse_churro_native_xml(xml)
        self.assertEqual(mode, "unclosed_line")
        self.assertEqual(text, "Sit pm")
        for leaked in ("Latin", "ltr", "Parchment", "Fragment", "Illegible"):
            self.assertNotIn(leaked, text)

    def test_truncated_gap_tag_stripped_cleanly(self) -> None:
        """A truncated trailing <Gap .../> tag is removed rather than emitted as text."""
        xml = (
            "<HistoricalDocument><Metadata><Language>Latin</Language></Metadata>"
            "<Page><Body><Line>Mox <Gap reason=\"illegible\" extent"
        )
        text, mode = parse_churro_native_xml(xml)
        self.assertEqual(mode, "unclosed_line")
        self.assertEqual(text, "Mox")

    def test_closed_lines_plus_trailing_unclosed_line(self) -> None:
        """Closed lines and a trailing unclosed line are both kept, joined by newlines."""
        xml = (
            "<HistoricalDocument><Metadata><Language>Latin</Language></Metadata>"
            "<Page><Body>"
            "<Line>In principio erat uerbum</Line>"
            "<Line>et uerbum erat apud <Illegible reason=\"faded\" ext"
        )
        text, mode = parse_churro_native_xml(xml)
        self.assertEqual(mode, "lines_partial_unclosed")
        self.assertEqual(text, "In principio erat uerbum\net uerbum erat apud")

    def test_truncated_inside_metadata_returns_empty(self) -> None:
        """Truncation inside <Metadata> before any body yields empty text, never prose."""
        xml = (
            "<HistoricalDocument><Metadata>"
            "<Language>Latin</Language>"
            "<Description>Fragment of a medieval"
        )
        text, mode = parse_churro_native_xml(xml)
        self.assertEqual(mode, "truncated_metadata")
        self.assertEqual(text, "")

    def test_above_inlined_and_html_entities_unescaped_after_tag_strip(self) -> None:
        """<Above> text is inlined, and entities are unescaped after tag stripping so a literal <nota> survives."""
        xml = (
            "<HistoricalDocument><Metadata><Language>Latin</Language></Metadata>"
            "<Page><Body>"
            "<Line>p<Above>er</Above> pater &amp; filius &lt;nota&gt;</Line>"
            "</Body></Page></HistoricalDocument>"
        )
        text, mode = parse_churro_native_xml(xml)
        self.assertEqual(mode, "lines")
        self.assertEqual(text, "per pater & filius <nota>")


class TestMetricsAndGentleTrim(unittest.TestCase):
    """Levenshtein, medieval folds, gentle trimmer behaviour, and per-item scoring."""

    def test_levenshtein_known_values(self) -> None:
        """Levenshtein matches hand-computed distances, including the abbreviation case."""
        self.assertEqual(levenshtein("", ""), 0)
        self.assertEqual(levenshtein("latin", "latin"), 0)
        self.assertEqual(levenshtein("kitten", "sitting"), 3)
        self.assertEqual(levenshtein("domini", "dñi"), 4)

    def test_medieval_folds(self) -> None:
        """Sign fold, u/v and i/j folds, ampersand/tironian et, and gap removal behave as specified."""
        self.assertEqual(skel("ſpiritꝓ"), "spiritp")
        self.assertEqual(skel("Juuenis"), "iuuenis")
        self.assertEqual(letters("pater ⁊ filius & ſpiritus [...3...]"), "pateretfiliusetspiritus")
        self.assertEqual(norm_diplomatic("  dñs [...2...]   rex \n\n  amen  "), "dñs rex\namen")

    def test_runaway_repeat_is_trimmed_but_short_legitimate_repeat_is_not(self) -> None:
        """A runaway loop is cut back to one copy; a two-fold repeat of a phrase in a long line is left intact."""
        loop = "Incipit liber " + ("et omnibus sanctis " * 8)
        self.assertEqual(gentle_trim(loop), "Incipit liber et omnibus sanctis")

        legit = (
            "Anno domini millesimo ducentesimo quinto de Marialua de Marialua in villa "
            "que dicitur sancta Maria in valle"
        )
        self.assertGreaterEqual(len(legit), 64)
        self.assertEqual(gentle_trim(legit), legit)

    def test_score_prediction_reports_both_trimmed_and_untrimmed_diplomatic_raw_cer(self) -> None:
        """A looped prediction is trimmed to zero trimmed CER while the untrimmed CER stays large."""
        ref = "Incipit liber et omnibus sanctis"
        pred_loop = "Incipit liber " + ("et omnibus sanctis " * 8)
        rec = score_prediction(pred_loop, ref, is_native_xml=False)
        self.assertTrue(rec["trimmed"])
        self.assertEqual(rec["trim_raw_d"], 0)
        self.assertEqual(rec["trim_raw_cer"], 0.0)
        self.assertGreater(rec["raw_d"], 100)
        self.assertGreater(rec["raw_cer"], 3.0)
        self.assertEqual(rec["trim_letter_cer"], 0.0)
        self.assertGreater(rec["letter_cer"], 3.0)


class TestKnownAnswerMicroTrimmedLetterCER(unittest.TestCase):
    """Hand-computed micro trimmed letter CER on three tiny items (no trimming applies below 64 chars)."""

    def test_micro_trimmed_letter_cer_matches_hand_computation(self) -> None:
        """Micro CER is sum(d)/sum(n) = 2/22, not the mean of per-item CERs (which would be about 0.0779)."""
        # Item 1: letters "paternoster" (n=11) vs "paternostr" -> one deletion, d=1.
        # Item 2: letters "amen" (n=4) vs "amen" -> d=0.
        # Item 3: letters "dominus" (n=7) vs "domnus" -> one deletion (i), d=1.
        items = [
            ("Pater noster", "Pater nostr"),
            ("amen", "amen"),
            ("dominus", "domnus"),
        ]
        recs = [score_prediction(pred, ref) for ref, pred in items]
        self.assertEqual([r["trim_letter_d"] for r in recs], [1, 0, 1])
        self.assertEqual([r["trim_letter_n"] for r in recs], [11, 4, 7])
        self.assertFalse(any(r["trimmed"] for r in recs))

        total_d = sum(int(r["trim_letter_d"]) for r in recs)
        total_n = sum(int(r["trim_letter_n"]) for r in recs)
        self.assertEqual(Fraction(total_d, total_n), Fraction(1, 11))

        summary = summarize_model_records(
            [dict(r, id=str(i), book="B", gpu="G", finish="stop") for i, r in enumerate(recs)]
        )
        self.assertEqual(summary["trim_letter_cer"], round(2 / 22, 6))
        self.assertEqual(summary["trim_letter_d"], 2)
        self.assertEqual(summary["trim_letter_n"], 22)


class TestBookClusterBootstrap(unittest.TestCase):
    """The bootstrap resamples whole books: one book carrying the whole difference gives a wide interval."""

    def _records(self, cluster_by_book: bool) -> tuple[list[dict], list[dict]]:
        """Build paired records: books 1-3 identical, book 4 worse for B; optionally each item its own cluster.

        Returns (records_a, records_b) for compare_models(). With cluster_by_book=False the book
        field is set to the item id, which turns the bootstrap into an item-level one for comparison.
        """
        a: list[dict] = []
        b: list[dict] = []
        for book_idx in range(1, 5):
            book = f"BOOK-{book_idx}"
            for item_idx in range(10):
                item_id = f"{book}-{item_idx:02d}"
                cluster = book if cluster_by_book else item_id
                d_a = 0 if book_idx == 4 else 2
                d_b = 4 if book_idx == 4 else 2
                a.append(_rec(item_id, cluster, d_a, 10))
                b.append(_rec(item_id, cluster, d_b, 10))
        return a, b

    def test_cluster_bootstrap_resamples_whole_books_and_interval_is_wide(self) -> None:
        """Book-level CI spans roughly [-0.3, 0] and does not exclude zero; item-level CI is much narrower and does exclude zero."""
        a_book, b_book = self._records(cluster_by_book=True)
        a_item, b_item = self._records(cluster_by_book=False)

        by_book = compare_models(a_book, b_book, name_a="A", name_b="B", B=4000, seed=20261128)
        by_item = compare_models(a_item, b_item, name_a="A", name_b="B", B=4000, seed=20261128)

        self.assertEqual(by_book["n_books"], 4)
        self.assertEqual(by_item["n_books"], 40)
        self.assertAlmostEqual(by_book["diff"], -0.1, places=6)

        width_book = by_book["ci95"][1] - by_book["ci95"][0]
        width_item = by_item["ci95"][1] - by_item["ci95"][0]
        # Whole-book resampling: P(book 4 not drawn) = (3/4)^4 ~ 0.32, so the upper bound is 0.
        self.assertFalse(by_book["ci_excludes_zero"])
        self.assertGreaterEqual(by_book["ci95"][0], -0.31)
        self.assertLessEqual(by_book["ci95"][0], -0.2)
        self.assertGreater(width_book, 2 * width_item)
        self.assertTrue(by_item["ci_excludes_zero"])


class TestIdMismatch(unittest.TestCase):
    """Reference and prediction ids must match exactly; any mismatch raises instead of shrinking the denominator."""

    def test_reference_prediction_id_mismatch_raises(self) -> None:
        """join_refs_preds() raises when a prediction id has no reference, and when a reference has no prediction."""
        refs = [{"id": "1", "ref": "a", "book": "B"}, {"id": "2", "ref": "b", "book": "B"}]
        extra_pred = [{"id": "1", "pred": "a"}, {"id": "2", "pred": "b"}, {"id": "3", "pred": "c"}]
        missing_pred = [{"id": "1", "pred": "a"}]
        with self.assertRaises(ValueError):
            join_refs_preds(refs, extra_pred)
        with self.assertRaises(ValueError):
            join_refs_preds(refs, missing_pred)

    def test_compare_models_id_mismatch_raises(self) -> None:
        """compare_models() raises on differing id sets between the two scored models."""
        a = [_rec("1", "B", 0, 4), _rec("2", "B", 0, 4)]
        b = [_rec("1", "B", 0, 4), _rec("3", "B", 0, 4)]
        with self.assertRaises(ValueError):
            compare_models(a, b, B=10)

    def test_cli_compare_with_mismatched_predictions_exits_2(self) -> None:
        """The CLI turns an id mismatch into exit code 2 and writes no report."""
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            short = td / "short.jsonl"
            short.write_text('{"id": "A-001", "pred": "In principio"}\n', encoding="utf-8")
            report = td / "report.json"
            code = cli_main(
                [
                    "compare",
                    "--refs", str(FIXTURES / "refs.jsonl"),
                    "--preds", f"a={FIXTURES / 'preds_a.jsonl'}",
                    "--preds", f"short={short}",
                    "--output", str(report),
                ]
            )
            self.assertEqual(code, 2)
            self.assertFalse(report.exists())


class TestBootstrapTies(unittest.TestCase):
    """Inclusive two-sided p-values and bootstrap reproducibility, ported from PR #2."""

    def test_all_ties_yields_p_one_not_zero(self) -> None:
        """When every cluster ties, the inclusive two-sided p is 1.0 rather than 0."""
        d_a = [2, 3, 1, 4]
        d_b = [2, 3, 1, 4]
        n = [20, 20, 20, 20]
        clusters = ["ms_1", "ms_2", "ms_3", "ms_4"]
        res = cluster_bootstrap(d_a, d_b, n, clusters, B=1000, seed=20261128)
        self.assertEqual(res["diff"], 0.0)
        self.assertEqual(res["frac_tie"], 1.0)
        self.assertEqual(res["p_two_sided"], 1.0)
        self.assertFalse(res["ci_excludes_zero"])

    def test_partial_ties_inclusive_p_exceeds_strict_exclusive_p(self) -> None:
        """Resamples that draw only tied clusters are counted, so the inclusive p exceeds the strict one."""
        d_a = [0, 5, 5, 5]
        d_b = [4, 5, 5, 5]
        n = [20, 20, 20, 20]
        clusters = ["ms_1", "ms_2", "ms_3", "ms_4"]
        res = cluster_bootstrap(d_a, d_b, n, clusters, B=4000, seed=20261128, return_diffs=True)
        diffs = res["_diffs"]
        strict_buggy_p = 2.0 * min(float((diffs < 0.0).mean()), float((diffs > 0.0).mean()))
        inclusive_p = res["p_two_sided"]
        self.assertGreater(res["frac_tie"], 0.25)
        self.assertEqual(strict_buggy_p, 0.0)
        # Exact theoretical P(all 4 draws in {ms_2, ms_3, ms_4}) = (3/4)^4 = 0.3164 -> 2*p >= 0.63
        self.assertGreater(inclusive_p, 0.55)

    def test_row_order_invariance(self) -> None:
        """Shuffling input rows does not change the diff, CI or p-value for a fixed seed."""
        d_a = [1, 2, 3, 4, 2, 1]
        d_b = [3, 4, 5, 4, 4, 2]
        n = [10, 15, 20, 12, 18, 10]
        clusters = ["ms_c", "ms_a", "ms_b", "ms_a", "ms_c", "ms_b"]
        r1 = cluster_bootstrap(d_a, d_b, n, clusters, B=1000, seed=20261128)
        order = [3, 0, 5, 2, 1, 4]
        r2 = cluster_bootstrap(
            [d_a[i] for i in order],
            [d_b[i] for i in order],
            [n[i] for i in order],
            [clusters[i] for i in order],
            B=1000,
            seed=20261128,
        )
        self.assertEqual(r1["diff"], r2["diff"])
        self.assertEqual(r1["ci95"], r2["ci95"])
        self.assertEqual(r1["p_two_sided"], r2["p_two_sided"])


class TestHolmAndHardwareParity(unittest.TestCase):
    """Holm step-down stops CI computation after the first non-rejection; GPU-SKU parity fails loud."""

    def test_holm_halts_ci_after_stop(self) -> None:
        """After the first non-rejection, later comparisons get ci_holm = None and a skipped status."""
        rng = np.random.default_rng(123)
        comps = [
            {"name": "h1_sig", "p_two_sided": 0.002, "_diffs": rng.normal(-0.05, 0.01, 500)},
            {"name": "h2_stop", "p_two_sided": 0.030, "_diffs": rng.normal(-0.02, 0.01, 500)},
            {"name": "h3_after", "p_two_sided": 0.040, "_diffs": rng.normal(-0.02, 0.01, 500)},
            {"name": "h4_after", "p_two_sided": 0.200, "_diffs": rng.normal(-0.01, 0.02, 500)},
        ]
        out = holm_step_down(comps, family_size=4, alpha=0.05)
        by_name = {c["name"]: c for c in out}

        self.assertTrue(by_name["h1_sig"]["rejected_holm"])
        self.assertIsNotNone(by_name["h1_sig"]["ci_holm"])
        self.assertEqual(by_name["h1_sig"]["ci_holm_status"], "tested_rejected")

        self.assertFalse(by_name["h2_stop"]["rejected_holm"])
        self.assertIsNotNone(by_name["h2_stop"]["ci_holm"])
        self.assertEqual(by_name["h2_stop"]["ci_holm_status"], "tested_not_rejected")

        for name in ("h3_after", "h4_after"):
            self.assertFalse(by_name[name]["rejected_holm"])
            self.assertFalse(by_name[name]["ci_holm_tested"])
            self.assertIsNone(by_name[name]["ci_holm"])
            self.assertEqual(by_name[name]["ci_holm_status"], "skipped_after_holm_stop")

    def test_hardware_parity_rejects_h100_vs_h200_mix(self) -> None:
        """Different GPU SKUs across compared runs raise in strict mode and are reported in non-strict mode."""
        recs_a = [{"id": "1", "gpu": "NVIDIA H100 80GB HBM3"}]
        recs_b = [{"id": "1", "gpu": "NVIDIA H200"}]
        with self.assertRaises(HardwareParityError):
            verify_hardware_parity({"run4": recs_a, "run6": recs_b}, strict=True)

        non_strict = verify_hardware_parity({"run4": recs_a, "run6": recs_b}, strict=False)
        self.assertFalse(non_strict["hardware_parity_ok"])
        self.assertIsNone(non_strict["common_gpu_sku"])
        self.assertTrue(any("different GPU SKUs" in msg for msg in non_strict["issues"]))

    def test_hardware_parity_rejects_missing_gpu_and_passes_pinned_sku(self) -> None:
        """Missing GPU metadata fails; one pinned SKU passes and is reported as the common SKU."""
        with self.assertRaises(HardwareParityError):
            verify_hardware_parity({"m": [{"id": "1"}]}, require_single_sku=True, strict=True)

        ok = verify_hardware_parity(
            {
                "realonly_s0": [{"id": "1", "gpu": "NVIDIA RTX PRO 6000 Blackwell Server Edition", "peft_version": "0.21"}],
                "base": [{"id": "1", "gpu": "NVIDIA RTX PRO 6000 Blackwell Server Edition", "peft_version": "0.21"}],
            },
            strict=True,
        )
        self.assertTrue(ok["hardware_parity_ok"])
        self.assertEqual(ok["common_gpu_sku"], "NVIDIA RTX PRO 6000 Blackwell Server Edition")


class TestCliEndToEnd(unittest.TestCase):
    """The score and compare subcommands run on the shipped fixtures and write the contract's shapes."""

    def test_score_and_compare_on_fixtures(self) -> None:
        """score writes one scored row per item; compare writes the contract's report keys and stamps the policy notice."""
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            scored_b = td / "b_scored.jsonl"
            report_path = td / "report.json"
            self.assertEqual(
                cli_main(
                    [
                        "score",
                        "--refs", str(FIXTURES / "refs.jsonl"),
                        "--preds", str(FIXTURES / "preds_b.jsonl"),
                        "--output", str(scored_b),
                    ]
                ),
                0,
            )
            rows = [json.loads(line) for line in scored_b.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(rows), 9)
            loop_row = next(r for r in rows if r["id"] == "B-002")
            self.assertTrue(loop_row["trimmed"])
            self.assertEqual(loop_row["book"], "BOOK-B")

            self.assertEqual(
                cli_main(
                    [
                        "compare",
                        "--refs", str(FIXTURES / "refs.jsonl"),
                        "--preds", f"a={FIXTURES / 'preds_a.jsonl'}",
                        "--preds", f"b={FIXTURES / 'preds_b.jsonl'}",
                        "--bootstrap-b", "500",
                        "--output", str(report_path),
                    ]
                ),
                0,
            )
            report = json.loads(report_path.read_text(encoding="utf-8"))
            for key in ("metric", "n_items", "n_books", "per_model", "comparisons", "B", "seed"):
                self.assertIn(key, report)
            self.assertEqual(report["n_items"], 9)
            self.assertEqual(report["n_books"], 3)
            self.assertEqual(report["B"], 500)
            self.assertEqual(report["seed"], 20261128)
            self.assertEqual(report["policy_notice"], POLICY_NOTICE)
            self.assertTrue(report["hardware_parity"]["hardware_parity_ok"])
            self.assertEqual(len(report["comparisons"]), 1)
            self.assertIn("per_book", report["comparisons"][0])
            self.assertLess(report["per_model"]["a"]["trim_letter_cer"], report["per_model"]["b"]["trim_letter_cer"])


if __name__ == "__main__":
    unittest.main()


class TestReportNames(unittest.TestCase):
    """The comparison report must keep the model names; the bootstrap count lives in bootstrap_B."""

    def test_compare_models_keeps_model_names(self):
        """A and B are the model names, not the replicate count (run1 printed 'synth vs 10000')."""
        from eval.bootstrap import compare_models
        recs = lambda d: [{"id": f"i{k}", "ref": "x", "book": f"b{k % 2}", "gpu": "G", "trim_letter_d": d, "trim_letter_n": 10}
                          for k in range(4)]
        out = compare_models(recs(1), recs(2), name_a="synth", name_b="real", B=50, seed=1)
        self.assertEqual((out["A"], out["B"], out["bootstrap_B"]), ("synth", "real", 50))
