import unittest
from cpu_lab import touched_lines, read_amplification, stage_bound


class MemoryWorkflow(unittest.TestCase):
    def test_stride_changes_traffic_and_bound(self):
        bounds = []
        for stride in (8, 64):
            lines = touched_lines(range(0, 8*stride, stride), 64)
            amplification = read_amplification(lines, 64, 8, 8)
            self.assertEqual(amplification, stride/8)
            bounds.append(stage_bound(8, lines*64, 1e12, 1e9, 0))
        self.assertEqual(bounds[1], 8*bounds[0])
