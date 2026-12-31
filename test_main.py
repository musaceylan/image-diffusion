import unittest

import torch
from main import KEEP, STEPS, corrupt, grid, sample, shapes, train


class DiffusionTests(unittest.TestCase):
    def test_schedule(self):
        self.assertTrue((KEEP.diff() < 0).all())
        x = shapes(2)
        t = torch.tensor([0, STEPS - 1])
        noisy = corrupt(x, t, torch.zeros_like(x))
        self.assertTrue(torch.allclose(noisy.square().mean(1), KEEP[t]))

    def test_reverse_chain(self):
        torch.set_num_threads(1)
        model = train(2)
        x = sample(model, 16)
        self.assertEqual(x.shape, (16, 64))
        self.assertTrue((x.abs() <= 1).all())
        self.assertEqual(grid(x).size, (400, 400))


if __name__ == "__main__":
    unittest.main()
