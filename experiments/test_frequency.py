import unittest,random
from src.frequency import energy,frequency
from src.hybrid import hybrid
class FrequencyTests(unittest.TestCase):
    def test_constant(self): self.assertEqual(energy([[2]*4]*4),0)
    def test_checker(self): self.assertAlmostEqual(energy([[(-1)**(i+j) for i in range(4)] for j in range(4)]),1)
    def test_bound(self):
        r=random.Random(12)
        for _ in range(100):
            self.assertTrue(0<=energy([[r.random() for i in range(4)] for j in range(4)])<=1)
    def test_recovery(self):
        p=[[0,1,0],[1,.2,.4],[.2,.3,.9]]
        self.assertEqual(frequency(p,0),hybrid(p))
