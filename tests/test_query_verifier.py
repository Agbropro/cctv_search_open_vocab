from __future__ import annotations

import unittest

import numpy as np

from src.adapter.fake_query import FakeQueryInterpreter
from src.adapter.fake_verifier import FakeVerifier
from src.domain.models import Query, Verdict, decide


class QueryTests(unittest.TestCase):
    def test_fake_parser_splits_common_attributes(self):
        query = FakeQueryInterpreter().interpret(
            "Cari orang berbaju hijau tua membawa laptop dengan tangan kanan",
            7,
        )
        self.assertEqual(query.target, "person")
        self.assertEqual(query.generation, 7)
        self.assertEqual(len(query.attributes), 3)
        self.assertIn("dark green", query.attributes[0])
        self.assertIn("laptop", query.attributes[1])
        self.assertIn("right hand", query.attributes[2])

    def test_describe_is_human_readable(self):
        query = Query("person", "person", ("is wearing blue",), 1)
        self.assertIn("1. is wearing blue", query.describe())


class VerifierTests(unittest.TestCase):
    def test_unknown_counts_in_denominator_without_immediate_failure(self):
        result = decide(
            [Verdict("a", "true"), Verdict("b", "true"), Verdict("c", "unknown")],
            0.65,
        )
        self.assertTrue(result.matched)
        self.assertAlmostEqual(result.score, 2 / 3)
        self.assertEqual(result.unknown_count, 1)

    def test_any_false_rejects_match(self):
        result = decide([Verdict("a", "true"), Verdict("b", "false")], 0.4)
        self.assertFalse(result.matched)
        self.assertEqual(result.false_count, 1)

    def test_fake_verifier_uses_same_decision_rule(self):
        query = Query("person", "person", ("is visible",), 1)
        result = FakeVerifier().verify(query, np.zeros((8, 8, 3), dtype=np.uint8), 0.65)
        self.assertTrue(result.matched)


if __name__ == "__main__":
    unittest.main()
