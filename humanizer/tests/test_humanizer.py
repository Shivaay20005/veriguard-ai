"""Tests for the Humanizer Lab package. Stdlib only.

    python -m unittest discover -s humanizer/tests -v
    python -m pytest humanizer/tests -q
"""
from __future__ import annotations

import unittest

from humanizer.lexicon import load_lexicon, load_swaps
from humanizer.metrics import burstiness, metrics
from humanizer.pipeline import RuleRewriter, fact_guard, humanize
from humanizer.scanner import scan
from humanizer.transforms import humanize_locally


class TestLexicon(unittest.TestCase):
    def test_data_files_load(self):
        lex = load_lexicon()
        self.assertIn("banned", lex)
        self.assertGreater(len(lex["patterns"]), 10)
        self.assertGreater(len(lex["contractions"]), 10)
        swaps = load_swaps()
        self.assertEqual(swaps["word_swaps"]["utilize"], "use")
        self.assertEqual(swaps["phrase_swaps"]["in order to"], "to")


class TestScanner(unittest.TestCase):
    def test_detects_banned_vocab_and_patterns(self):
        text = (
            "In today's fast-paced world, it is important to note that we must delve into the "
            "intricate tapestry of the evolving landscape \u2014 not just to understand it, but to shape it."
        )
        result = scan(text)
        ids = {finding["id"] for finding in result["findings"]}
        self.assertIn("not_just_but", ids)
        self.assertIn("em_dash", ids)
        self.assertTrue("staged_opener" in ids or "formulaic_openers" in ids)
        self.assertIn("core_ai_vocabulary", ids)
        self.assertGreater(result["weighted"], 0)
        self.assertLessEqual(result["score"], 100.0)

    def test_clean_prose_scores_low(self):
        text = (
            "I walked to the shop at noon. It was closed. The sign said the owner had gone "
            "to the bank, which took about twenty minutes, so I sat on the step and waited."
        )
        result = scan(text)
        self.assertLess(result["total"], 3)

    def test_no_overlapping_findings(self):
        result = scan("in the realm of the realm of")
        findings = result["findings"]
        for prev, cur in zip(findings, findings[1:]):
            self.assertLessEqual(prev["end"], cur["start"])


class TestMetrics(unittest.TestCase):
    def test_burstiness_on_mixed_lengths(self):
        text = "Short. This sentence is a good deal longer than the first one in this test."
        burst = burstiness(text)
        self.assertEqual(burst["sentences"], 2)
        self.assertGreater(burst["range"], 0)

    def test_metrics_shape(self):
        measured = metrics("One. Two two. Three three three.")
        for key in ("words", "burstiness", "type_token_ratio", "punctuation", "repeated_openers"):
            self.assertIn(key, measured)


class TestTransforms(unittest.TestCase):
    def test_single_pass_catches_hard_rules(self):
        original = (
            "It is important to note that we should utilize this robust approach; "
            "moreover, it is very useful. She said, \u201chello\u201d \u2014 and left."
        )
        out = humanize_locally(original)
        text = out["text"]
        self.assertTrue(out["changed"])
        self.assertNotIn("utilize", text)
        self.assertNotIn("robust", text)
        self.assertNotIn(";", text)
        self.assertNotIn("\u2014", text)
        self.assertNotIn("\u201c", text)
        self.assertNotIn("It is important to note", text)

    def test_deletion_keeps_sentence_readable(self):
        out = humanize_locally("This is a seamless process.")
        self.assertNotIn("seamless", out["text"])
        self.assertNotIn("  ", out["text"])
        self.assertTrue(out["text"].endswith("."))

    def test_keep_terms_are_untouched(self):
        out = humanize_locally(
            "Our robust pipeline uses runtime values.", options={"keep_terms": ["robust"]}
        )
        self.assertIn("robust", out["text"])

    def test_fact_guard(self):
        missing = fact_guard(
            "The study of 120 people ran from 2019 to 2024.",
            "A study ran for several years.",
        )
        self.assertIn("numbers", missing)
        self.assertNotIn(
            "numbers", fact_guard("It costs 5 dollars.", "It costs 5 bucks.")
        )


class TestPipeline(unittest.TestCase):
    def test_rule_pipeline_reduces_tells_and_keeps_numbers(self):
        text = (
            "In today's fast-paced world, it is important to note that 42 teams shipped 7 features. "
            "Moreover, we must delve into this intricate tapestry, showcasing the evolving landscape. "
            "It is a testament to the team \u2014 not just a result, but a promise."
        )
        before = scan(text)
        result = humanize(text, rewriter=RuleRewriter())
        after = scan(result["text"])
        self.assertLess(after["weighted"], before["weighted"])
        self.assertIn("42", result["text"])
        self.assertIn("7", result["text"])

    def test_detector_guided_loop_uses_scores(self):
        def detector(value):
            return 0.9 if value.startswith("This is the draft") else 0.4

        class Fake:
            name = "fake"

            def __init__(self):
                self.calls = 0

            def rewrite(self, text, instruction=""):
                self.calls += 1
                return "A shorter human take on the draft text."

        rewriter = Fake()
        result = humanize(
            "This is the draft text that scores badly.",
            rewriter=rewriter,
            detector=detector,
            max_rounds=1,
        )
        self.assertEqual(result["before"]["detector"], 0.9)
        self.assertEqual(result["after"]["detector"], 0.4)
        self.assertEqual(result["accepted_round"], 1)
        self.assertEqual(rewriter.calls, 1)

    def test_guard_rejects_rewrite_that_drops_a_number(self):
        class Bad:
            name = "bad"

            def rewrite(self, text, instruction=""):
                return "Completely different words with no figures."

        result = humanize(
            "The budget is 4500 dollars for 12 months.",
            rewriter=Bad(),
            max_rounds=1,
        )
        self.assertEqual(result["text"], "The budget is 4500 dollars for 12 months.")
        self.assertEqual(result["warnings"] and "anchors" in result["warnings"][0], True)


if __name__ == "__main__":
    unittest.main()
