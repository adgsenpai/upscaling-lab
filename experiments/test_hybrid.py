import unittest, random
from src.hybrid import hybrid, weight, benchmark
from src.boundary import separable, corrected
class HybridTests(unittest.TestCase):
    def test_additive(self):
        x=[[i*i+j*j for i in range(5)] for j in range(5)]
        self.assertEqual(hybrid(x),separable(x,corrected))
    def test_bounds(self):
        rng=random.Random(42)
        x=[[rng.random() for i in range(5)] for j in range(5)]
        y=hybrid(x)
        for j in range(4):
            for i in range(4):
                v=x[j][i:i+2]+x[j+1][i:i+2]
                self.assertLessEqual(min(v),y[2*j+1][2*i+1])
                self.assertLessEqual(y[2*j+1][2*i+1],max(v))
        self.assertEqual([r[::2] for r in y[::2]],x)
    def test_weight(self):
        self.assertEqual(weight(1,2,3,4),0)
        self.assertGreater(weight(0,0,0,1),.9)
        with self.assertRaises(ValueError): weight(0,0,0,0,0)
    def test_benchmark(self):
        self.assertEqual(len(benchmark()),27)
