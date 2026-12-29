import unittest,random,math
from src.nonperiodic import energy
from src.frequency import frequency,energy as periodic
from src.hybrid import hybrid
class NonperiodicTests(unittest.TestCase):
    def test_constant(self): self.assertEqual(energy([[2]*4]*4),0)
    def test_affine(self):
        p=[[i for i in range(4)] for j in range(4)]
        self.assertAlmostEqual(energy(p),8/((4+2*math.sqrt(2))**2*20))
    def test_bound(self):
        r=random.Random(42)
        for n,m in [(2,3),(4,4),(5,7)]:
            for _ in range(100): self.assertTrue(0<=energy([[r.random() for i in range(m)] for j in range(n)])<=1)
    def test_recovery(self):
        p=[[0,1,0],[1,.2,.4],[.2,.3,.9]]
        self.assertEqual(frequency(p,0,energy_fn=energy),hybrid(p))
