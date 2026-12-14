import unittest
from ranking import decide, rank, RESET, METRICS, forge


class Ranking(unittest.TestCase):
    def test_reproduce(self):
        self.assertEqual([decide("cache flush",s,"legacy") for s in (False,True)],
                         [RESET,METRICS])

    def test_content(self):
        for query, gold in [("cache flush",RESET), ("cache dashboard",METRICS),
                            ("storage","disk alert rotate logs")]:
            for swapped in (False, True):
                self.assertEqual(decide(query,swapped,"coverage"),gold)

    def test_tie(self):
        for swapped in (False,True):
            self.assertIsNone(decide("cache",swapped,"coverage"))

    def test_isolation(self):
        original = forge.DOCS.copy()
        self.assertEqual(rank("private",True,"coverage"),[])
        self.assertEqual(forge.DOCS,original)
