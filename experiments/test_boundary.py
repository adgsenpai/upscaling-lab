import unittest, random
from src.boundary import corrected,separable,benchmark
class BoundaryTests(unittest.TestCase):
    def test_affine(self):
        for n in range(2,20):
            y=corrected([.2+.03*i for i in range(n)])
            for i,v in enumerate(y): self.assertAlmostEqual(v,.2+.015*i)
    def test_bounds(self):
        rng=random.Random(42)
        for _ in range(100):
            x=[rng.random() for i in range(8)]
            y=corrected(x)
            self.assertEqual(y[::2],x)
            for i,(a,b) in enumerate(zip(x,x[1:])):
                self.assertTrue(min(a,b)<=y[2*i+1]<=max(a,b))
    def test_plane(self):
        y=separable([[.1*i+.2*j for i in range(5)] for j in range(4)],corrected)
        for j,r in enumerate(y):
            for i,v in enumerate(r): self.assertAlmostEqual(v,.05*i+.1*j)
    def test_benchmark(self):
        self.assertLess(benchmark()['plane']['corrected'],1e-28)

