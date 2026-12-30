import random
import unittest
from src.interpolation import blend, benchmark

class InterpolationTests(unittest.TestCase):
    def test_properties(self):
        r=random.Random(42)
        for _ in range(1000):
            a,b,f,t,p,q=[r.random() for _ in range(6)]
            z=blend(a,b,f,t,p,q)
            self.assertTrue(min(a,b,f)-1e-14<=z<=max(a,b,f)+1e-14)
            self.assertAlmostEqual(z,blend(b,a,f,1-t,q,p))
            self.assertAlmostEqual(blend(a,a,a,t,p,q),a)
            self.assertAlmostEqual(blend(a,b,f,t,0,0),f)
            self.assertAlmostEqual(blend(a,b,a,0,p,q),a)
            self.assertAlmostEqual(blend(a,b,b,1,p,q),b)
    def test_stability(self):
        r=random.Random(43)
        for _ in range(1000):
            a,b,f,t,p,q,c,d,g=[r.random() for _ in range(9)]
            self.assertLessEqual(abs(blend(a,b,f,t,p,q)-blend(c,d,g,t,p,q)),max(abs(a-c),abs(b-d),abs(f-g))+1e-14)
    def test_benchmark(self):
        b=benchmark()
        self.assertEqual(b,benchmark())
        self.assertLess(b['correct']['motion'],b['correct']['regularized'])
        self.assertEqual(b['both_hidden']['motion'],b['both_hidden']['crossfade'])

    def test_adaptive(self):
        from src.interpolation import adaptive_blend
        rng=random.Random(44)
        for _ in range(1000):
            a,b,f,t,p,q=[rng.random() for _ in range(6)]
            r=adaptive_blend(a,b,f,t,p,q)
            s=(1-t)*p+t*q
            m=((1-t)*p*a+t*q*b)/s
            self.assertLessEqual(abs(r-m),abs(blend(a,b,f,t,p,q)-m)+1e-14)
            self.assertTrue(min(a,b,f)-1e-14<=r<=max(a,b,f)+1e-14)
            self.assertAlmostEqual(r,adaptive_blend(b,a,f,1-t,q,p))
            self.assertAlmostEqual(adaptive_blend(a,b,f,t,1,1),(1-t)*a+t*b)
            self.assertAlmostEqual(adaptive_blend(a,b,f,t,0,0),f)
        with self.assertRaises(ValueError):
            adaptive_blend(0,1,0,.5,1,1,0)
        results=benchmark()
        self.assertLess(results['one_hidden']['adaptive'],results['one_hidden']['regularized'])
        self.assertAlmostEqual(results['correct']['adaptive'],0)
        self.assertAlmostEqual(results['wrong']['adaptive'],results['wrong']['crossfade'])
