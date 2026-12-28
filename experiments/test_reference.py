import unittest
from src.reference import Scheduler, expand_luminance
class TestReference(unittest.TestCase):
    def test_scheduler(self):
        s=Scheduler(stable=3)
        for _ in range(3): s.update(2)
        self.assertEqual(s.profile,1)
        self.assertEqual(s.update(2,True),0)
    def test_hdr(self):
        self.assertEqual(expand_luminance(0),0)
        self.assertEqual(expand_luminance(1),4)
        self.assertLess(expand_luminance(.2),expand_luminance(.8))

