import unittest
from src.motion_confidence import sample,confidence,step,benchmark
class MotionTests(unittest.TestCase):
    def test_sampling(self):
        self.assertEqual(sample([[0,1],[2,3]],.5,.5),1.5)
        self.assertIsNone(sample([[0]],-.01,0))
    def test_gates(self):
        self.assertEqual(confidence((0,0),(1,0),0,'hard'),0)
        self.assertEqual(confidence((0,0),(1,0),0,'compact'),0)
        self.assertEqual(confidence((2,0),(-2,0),0,'gaussian'),1)
        self.assertLess(confidence((2,0),(-2,0),.2,'joint'),1)
    def test_invalid(self):
        self.assertEqual(step([[.3]],[[.5]],[[.5]],[[1]],[[0]],[[0]],[[0]],'joint'),[[.3]])
    def test_benchmark(self):
        b=benchmark()
        self.assertEqual(b,benchmark())
        self.assertLess(b['inconsistent']['hard'],b['inconsistent']['btf'])
        self.assertEqual(b['consistent_wrong']['hard'],b['consistent_wrong']['btf'])
