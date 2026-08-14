import unittest

import numpy as np
import torch

from utils.camera_conversion import convert3x4_4x4


class TestConvert3x4_4x4(unittest.TestCase):
    def _assert_last_row_homogeneous(self, output):
        last_row = output[..., 3, :]
        if torch.is_tensor(last_row):
            last_row = last_row.numpy()
        np.testing.assert_allclose(last_row, [0, 0, 0, 1])

    def test_valid_torch(self):
        out_2d = convert3x4_4x4(torch.rand(3, 4))
        self.assertEqual(out_2d.shape, (4, 4))
        self._assert_last_row_homogeneous(out_2d)

        out_3d = convert3x4_4x4(torch.rand(5, 3, 4))
        self.assertEqual(out_3d.shape, (5, 4, 4))
        self._assert_last_row_homogeneous(out_3d)

    def test_valid_numpy(self):
        out_2d = convert3x4_4x4(np.random.rand(3, 4).astype(np.float32))
        self.assertEqual(out_2d.shape, (4, 4))
        self._assert_last_row_homogeneous(out_2d)

        out_3d = convert3x4_4x4(np.random.rand(5, 3, 4).astype(np.float32))
        self.assertEqual(out_3d.shape, (5, 4, 4))
        self._assert_last_row_homogeneous(out_3d)

    def test_invalid_torch(self):
        for shape in [(4, 3), (3, 3), (2, 4), (5, 4, 4), (2, 5, 3, 4)]:
            with self.subTest(shape=shape):
                x = torch.rand(shape)
                with self.assertRaises(ValueError):
                    convert3x4_4x4(x)

    def test_invalid_numpy(self):
        for shape in [(4, 3), (3, 3), (2, 4), (5, 4, 4), (2, 5, 3, 4)]:
            with self.subTest(shape=shape):
                x = np.random.rand(*shape).astype(np.float32)
                with self.assertRaises(ValueError):
                    convert3x4_4x4(x)

