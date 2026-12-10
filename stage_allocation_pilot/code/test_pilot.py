import unittest
import numpy as np
import cv2
from allocation import choose
from analyze import pair_metrics


class PilotTests(unittest.TestCase):
    def test_budget(self):
        for costs in ([1, 3, 12], [2, 2, 2], [.1, 1, 20]):
            for direction in ([2,1,.5], [.5,1,2]):
                steps = choose(costs, direction)
                self.assertLessEqual(abs(sum(c*s for c,s in zip(costs,steps)) / (10*sum(costs))-1), .020001)
                self.assertNotEqual(steps, [10,10,10])
    def test_backward_warp(self):
        rng = np.random.RandomState(42)
        a = cv2.GaussianBlur(rng.randint(0,256,(96,128)).astype('uint8'), (5,5), 0)
        b = cv2.warpAffine(a, np.float32([[1,0,3],[0,1,0]]), (128,96))
        motion, error = pair_metrics(a,b)
        self.assertGreater(motion,2.)
        self.assertLess(motion,4.)
        self.assertLess(error, np.abs(a.astype(float)-b.astype(float)).mean()/255)
    def test_static(self):
        a = np.zeros((64,64),np.uint8)
        self.assertEqual(pair_metrics(a,a), (0.,0.))

if __name__ == '__main__': unittest.main()
