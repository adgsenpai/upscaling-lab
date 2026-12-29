import unittest, random, math
from src.temporal import fuse, warp, benchmark

class TemporalTests(unittest.TestCase):
    def test_bounds(self):
        r=random.Random(42)
        for _ in range(1000):
            s,h,k=r.random(),r.random(),r.random()
            v=fuse(s,h,k)
            self.assertTrue(min(s,h)-1e-15<=v<=max(s,h)+1e-15)
            self.assertLessEqual(abs(v-s),.08/math.sqrt(math.e)+1e-15)
    def test_contraction(self):
        r=random.Random(43)
        for _ in range(1000):
            s,h,j=r.random(),r.random(),r.random()
            self.assertLessEqual(abs(fuse(s,h)-fuse(s,j)),.8*abs(h-j)+1e-15)
    def test_warp(self):
        h,v=warp([[0,1],[2,3]],.5,.5)
        self.assertEqual(h[0][0],1.5)
        self.assertFalse(v[1][1])
    def test_reset(self):
        self.assertEqual(fuse(.3,.8,0),.3)
    def test_benchmark(self):
        b=benchmark()
        self.assertLess(b['static']['btf'],b['static']['current'])
        self.assertEqual(b,benchmark())
