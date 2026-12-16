import os
import sys
import tempfile
import types
import unittest
from unittest import mock

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

if "ZSSRforKernelGAN" not in sys.modules:
    package = types.ModuleType("ZSSRforKernelGAN")
    package.__path__ = []
    zssr_module = types.ModuleType("ZSSRforKernelGAN.ZSSR")
    zssr_module.ZSSR = object
    sys.modules["ZSSRforKernelGAN"] = package
    sys.modules["ZSSRforKernelGAN.ZSSR"] = zssr_module

import configs
import data
import util


class KernelGANRegressionTests(unittest.TestCase):
    def test_cli_n_filtering_is_int_and_zeroize_works(self):
        with tempfile.TemporaryDirectory() as tmp:
            forward_tmp = tmp.replace("\\", "/")
            with mock.patch.object(configs.Config, "set_gpu_device", lambda self: None):
                conf = configs.Config().parse([
                    "--input_image_path", forward_tmp + "/input.png",
                    "--output_dir_path", forward_tmp + "/results",
                    "--max_iters", "1",
                    "--n_filtering", "40",
                ])
        self.assertIsInstance(conf.n_filtering, int)
        self.assertEqual(conf.n_filtering, 40)
        kernel = np.ones((13, 13), dtype=np.float64) / 169.0
        filtered = util.zeroize_negligible_val(kernel, conf.n_filtering)
        self.assertEqual(filtered.shape, kernel.shape)
        self.assertAlmostEqual(float(filtered.sum()), 1.0, places=6)

    def test_discriminator_crop_noise_does_not_pollute_source_image(self):
        generator = object.__new__(data.DataGenerator)
        generator.g_input_shape = 8
        generator.d_input_shape = 8
        generator.input_image = np.full((16, 16, 3), 0.5, dtype=np.float64)
        generator.in_rows = 16
        generator.in_cols = 16
        generator.crop_indices_for_g = np.array([0])
        generator.crop_indices_for_d = np.array([0])
        original = generator.input_image.copy()
        np.random.seed(0)

        def fake_im2tensor(array):
            return np.array(array, copy=True)

        with mock.patch.object(data, "im2tensor", side_effect=fake_im2tensor):
            noisy_crop = generator.next_crop(for_g=False, idx=0)
            clean_crop = generator.next_crop(for_g=True, idx=0)

        np.testing.assert_array_equal(generator.input_image, original)
        np.testing.assert_allclose(clean_crop, 0.5)
        self.assertFalse(np.array_equal(noisy_crop, clean_crop))


if __name__ == "__main__":
    unittest.main()
