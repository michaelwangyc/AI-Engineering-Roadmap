"""Recompute the course's numerical assumptions independently of the lab measurements."""
import math
import unittest


class WorkedExamples(unittest.TestCase):
    def test_projection_ridge(self):
        def intensity(m):
            k=n=1024
            return 2*m*k*n/(2*(m*k+k*n+m*n))
        self.assertLess(intensity(1),1)
        self.assertAlmostEqual(intensity(64),56.888889,places=5)
        self.assertLess(intensity(5),5)
        self.assertGreaterEqual(intensity(6),5)

    def test_launch_geometry_and_residency(self):
        self.assertEqual(tuple(math.ceil(n/16) for n in (67,53,35)),(5,4,3))
        blocks=min(64//8,65536//(256*32),64//20)
        self.assertEqual(blocks*8/64,.375)
        self.assertEqual(2*16**2*4,2048)

    def test_training_and_communication(self):
        self.assertEqual((1*2+3*6)/4,5)
        self.assertEqual(2*(8-1)*128/8,224)
        self.assertEqual(1e9*(2+2+2*4)/1e9,12)

    def test_transfer_and_page_budget(self):
        payload=2*32*4096*8*128*2
        self.assertEqual(payload/(25*2**30),.02)
        self.assertEqual(2*2*3*2*8*4,768)
        self.assertEqual(sum(math.ceil((p+g-1)/4) for p,g in [(5,8),(5,8),(2,6),(1,4)]),9)

    def test_speculative_distribution(self):
        target=[.5,.5]
        draft=[.8,.2]
        accepted=[min(p,q) for p,q in zip(target,draft)]
        residual=[max(p-q,0) for p,q in zip(target,draft)]
        reject=1-sum(accepted)
        recovered=[a+reject*r/sum(residual) for a,r in zip(accepted,residual)]
        for actual,expected in zip(recovered,target):
            self.assertAlmostEqual(actual,expected)
