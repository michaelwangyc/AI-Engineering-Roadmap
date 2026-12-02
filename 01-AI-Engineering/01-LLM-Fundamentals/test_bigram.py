import math
import unittest

from bigram import BOS, EOS, BigramModel


class BigramTests(unittest.TestCase):
    def setUp(self) -> None:
        self.model = BigramModel(["i like tea", "i like tea", "i like coffee"])

    def test_normalized_rows_and_boundaries(self) -> None:
        for prefix in ([], ["i"], ["like"], ["tea"], ["coffee"]):
            with self.subTest(prefix=prefix):
                probabilities = self.model.distribution(prefix)
                self.assertAlmostEqual(sum(probabilities.values()), 1.0)
                self.assertGreater(min(probabilities.values()), 0)
                self.assertIn(EOS, probabilities)
                self.assertNotIn(BOS, probabilities)
        self.assertAlmostEqual(self.model.distribution([])["i"], 4 / 8)

    def test_continuation_probability(self) -> None:
        score = self.model.log_probability(["i", "like"], ["tea", EOS])
        self.assertAlmostEqual(math.exp(score), (3 / 8) * (3 / 7))

    def test_prefix_uses_only_last_token(self) -> None:
        self.assertEqual(self.model.distribution(["i", "like"]), self.model.distribution(["like"]))

    def test_generation_stops_at_eos_or_budget(self) -> None:
        self.assertEqual(self.model.generate(["like"], 5), ["tea", EOS])
        self.assertEqual(self.model.generate(["like"], 1), ["tea"])
        self.assertEqual(self.model.generate(["like"], 0), [])

    def test_invalid_inputs(self) -> None:
        with self.assertRaises(ValueError):
            BigramModel(["tea"], alpha=0)
        with self.assertRaises(ValueError):
            self.model.distribution(["unknown"])
        with self.assertRaises(ValueError):
            self.model.log_probability(["like"], [EOS, "tea"])


if __name__ == "__main__":
    unittest.main()
