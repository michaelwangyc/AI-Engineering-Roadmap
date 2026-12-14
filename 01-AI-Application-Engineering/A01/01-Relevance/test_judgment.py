import unittest
from fractions import Fraction
from judgment import agreement, losses


class JudgmentTests(unittest.TestCase):
    def test_hand_calculation_and_reordering(self):
        a = dict(zip("RMCFLPN", "AAAAASS"))
        b = dict(zip("NPLFCMR", "SSAACAA"))
        self.assertEqual(agreement(a, b), (Fraction(6,7), Fraction(24,49), Fraction(18,25)))

    def test_unpaired(self):
        for other in ({}, {"M":"answer"}):
            with self.assertRaises(ValueError):
                agreement({"R":"answer"}, other)

    def test_constant(self):
        self.assertIsNone(agreement({"R":"answer"}, {"R":"answer"})[-1])

    def test_tie_and_low_response(self):
        costs = losses(.5, 10, 1, 4, .25)
        self.assertEqual(costs["clarify"], costs["abstain"])
        self.assertEqual(losses(.6, 10, 1, 4, .125)["clarify"], 4.5)

    def test_invalid_inputs(self):
        for args in [(1.1,10,1,4,.75), (.6,-10,1,4,.75), (.6,10,1,4,-.1)]:
            with self.assertRaises(ValueError):
                losses(*args)
