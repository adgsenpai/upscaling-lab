import unittest
from src.math_engine import *
class MathTests(unittest.TestCase):
    def test_constant(self): self.assertEqual(upscale([.3]*5),[.3]*9)
    def test_samples(self): self.assertEqual(upscale([0,1,0,1])[::2],[0,1,0,1])
    def test_bounds(self):
        x=[0,1,.2,.8]
        y=upscale(x)
        for i,(a,b) in enumerate(zip(x,x[1:])):
            self.assertTrue(min(a,b)<=y[2*i+1]<=max(a,b))
    def test_temporal(self):
        self.assertEqual(temporal_fusion([.5],[.5]),[.5])
        self.assertGreater(temporal_fusion([1],[0])[0],.99)
    def test_hdr(self):
        y=[hdr_curve(i/100) for i in range(101)]
        self.assertEqual((y[0],y[-1]),(0,4))
        self.assertTrue(all(a<b for a,b in zip(y,y[1:])))
    def test_benchmark(self):
        self.assertEqual(len(benchmark()),3)

