import unittest
from batching import model


class Batching(unittest.TestCase):
    def test_counts(self):
        self.assertEqual(model(1)[:2],(2097152,4202496))
        self.assertEqual(model(16)[:2],(33554432,4325376))

    def test_transition(self):
        self.assertLess(model(10)[2],100)
        self.assertEqual(model(11)[2],100)

    def test_no_reuse(self):
        self.assertAlmostEqual(model(1)[2],model(64,reuse=False)[2])

    def test_empty(self):
        with self.assertRaises(ValueError):
            model(0)
