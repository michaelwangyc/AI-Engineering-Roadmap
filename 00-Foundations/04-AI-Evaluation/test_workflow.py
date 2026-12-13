import unittest
from cpu_lab import qualified_rate, paired_delta, transitions


class PairedReleaseWorkflow(unittest.TestCase):
    def test_tie_can_hide_a_regression(self):
        before = [int(t<=100) for t in (80, 110, 90)]
        after = [1, 1, 0]
        self.assertEqual(qualified_rate([1]*3, [80, 110, 90], 100), 2/3)
        self.assertEqual(qualified_rate(after, [95]*3, 100), 2/3)
        self.assertEqual(paired_delta(before, after), 0)
        self.assertEqual(transitions(before, after), (1, 1))

    def test_incomplete_pair_fails(self):
        with self.assertRaises(ValueError):
            paired_delta([1, 0], [1])
