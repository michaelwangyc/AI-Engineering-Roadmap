import unittest
from lab import CASES, evaluate, predict, score, validate


class Relevance(unittest.TestCase):
    def test_unique_tasks(self):
        validate(CASES)
        with self.assertRaises(ValueError):
            validate(CASES + CASES[:1])

    def test_bad_span_or_tenant(self):
        for evidence in [{"d1":"rotate logs"}, {"d3":"private"}, {"d1":""}, {}]:
            with self.assertRaises(ValueError):
                validate([dict(CASES[0], evidence=evidence)])

    def test_ambiguous(self):
        self.assertEqual(predict("cache", "", "blue", "context"), ("clarify", []))
        self.assertEqual(score(CASES[2], "abstain", []), (False,None,None))

    def test_rank_loss(self):
        self.assertEqual(score(CASES[1],"answer",["d1","d4"]), (False,False,1.0))

    def test_partial_recall(self):
        row = dict(CASES[0], evidence={"d1":"restart worker","d4":"inspect dashboard"})
        self.assertEqual(score(row,"answer",["d1","d1"]), (True,True,.5))

    def test_reject_foreign_even_below_cutoff(self):
        with self.assertRaises(PermissionError):
            score(CASES[0],"answer",["d1","d2","d3"])

    def test_stages(self):
        for mode, misses in [("literal",["M","C","F"]),("alias",["M","C"]),("expand",["C"]),("context",[])]:
            self.assertEqual([k for k,v in evaluate(mode).items() if not v[0]],misses)

    def test_unseen_paraphrase(self):
        # A known limitation. "telemetry" is absent from this corpus.
        self.assertEqual(predict("cache","telemetry","blue","context")[1][0],"d1")
