import unittest
from src.directional import center,reconstruct,benchmark
class DirectionalTests(unittest.TestCase):
    def test_bounds(self):
        import itertools
        for a,b,c,d in itertools.product((0,.3,1),repeat=4):
            self.assertTrue(min(a,b,c,d)-1e-12<=center(a,b,c,d)<=max(a,b,c,d)+1e-12)
    def test_affine(self):
        self.assertAlmostEqual(center(.1,.3,.4,.6),.35)
    def test_symmetry(self):
        self.assertAlmostEqual(center(.1,.2,.8,.4),center(.2,.1,.4,.8))
    def test_samples(self):
        x=[[0,1],[.3,.7]]
        self.assertEqual([r[::2] for r in reconstruct(x)[::2]],x)
    def test_counterexample(self):
        self.assertNotAlmostEqual(center(0,0,0,1),.25)
    def test_benchmark(self):
        self.assertEqual(len(benchmark()),27)

