import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from PIL import Image

from neural import (
    build_dino_transform,
    load_dino_image,
    load_dino_model,
    choose_device,
)


class TestDinoPreprocessing(unittest.TestCase):

    def setUp(self):
        # Create a temporary directory for synthetic images.
        self.temp_dir = TemporaryDirectory()
        self.root = Path(self.temp_dir.name)

        self.transform = build_dino_transform()

    def tearDown(self):
        # Remove temporary images after each test.
        self.temp_dir.cleanup()

    def test_rgb_image(self):
        # Create a non-square RGB image.
        path = self.root / "rgb.png"

        image = Image.new("RGB", (640, 480), (100, 150, 200))
        image.save(path)

        tensor = load_dino_image(path, self.transform)

        self.assertEqual(tuple(tensor.shape), (3, 256, 256))
        self.assertEqual(tensor.dtype, torch.float32)
        self.assertTrue(torch.isfinite(tensor).all().item())

    def test_grayscale_conversion(self):
        # Grayscale images must be converted to RGB.
        path = self.root / "gray.png"

        image = Image.new("L", (320, 240), 128)
        image.save(path)

        tensor = load_dino_image(path, self.transform)

        self.assertEqual(tuple(tensor.shape), (3, 256, 256))
        self.assertTrue(torch.isfinite(tensor).all().item())

    def test_imagenet_normalization(self):
        # Verify normalization using known RGB values.
        path = self.root / "normalization.png"

        image = Image.new("RGB", (256, 256), (255, 0, 128))
        image.save(path)

        tensor = load_dino_image(path, self.transform)

        expected_red = (1.0 - 0.485) / 0.229
        expected_green = (0.0 - 0.456) / 0.224
        expected_blue = (128.0 / 255.0 - 0.406) / 0.225

        self.assertAlmostEqual(
            tensor[0, 0, 0].item(),
            expected_red,
            places=5
        )

        self.assertAlmostEqual(
            tensor[1, 0, 0].item(),
            expected_green,
            places=5
        )

        self.assertAlmostEqual(
            tensor[2, 0, 0].item(),
            expected_blue,
            places=5
        )

    def test_bicubic_resize_without_crop(self):
        # Compare preprocessing with direct bicubic resizing.
        path = self.root / "pattern.png"

        rng = np.random.default_rng(42)

        pixels = rng.integers(
            0, 256,
            size=(180, 400, 3),
            dtype=np.uint8
        )

        image = Image.fromarray(pixels)
        image.save(path)

        tensor = load_dino_image(path, self.transform)

        resized = image.resize(
            (256, 256),
            Image.Resampling.BICUBIC
        )

        expected = torch.from_numpy(
            np.array(resized)
        ).permute(2, 0, 1).float() / 255.0

        mean = torch.tensor(
            [0.485, 0.456, 0.406]
        ).view(3, 1, 1)

        std = torch.tensor(
            [0.229, 0.224, 0.225]
        ).view(3, 1, 1)

        expected = (expected - mean) / std

        self.assertTrue(
            torch.allclose(tensor, expected, atol=1e-5)
        )

    def test_missing_image(self):
        # Missing images must raise an exception.
        path = self.root / "missing.png"

        with self.assertRaises(FileNotFoundError):
            load_dino_image(path, self.transform)

    def test_cpu_device(self):
        device = choose_device("cpu", torch)

        self.assertEqual(device.type, "cpu")

    def test_auto_device(self):
        device = choose_device("auto", torch)

        expected = (
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        self.assertEqual(device.type, expected)

    @unittest.skipIf(
        torch.cuda.is_available(),
        "CUDA is available on this system"
    )
    def test_unavailable_cuda(self):
        # Explicit CUDA requests must fail if unavailable.
        with self.assertRaises(RuntimeError):
            choose_device("cuda", torch)

    @unittest.skipUnless(
        os.environ.get("TEST_DINO_MODEL") == "1",
        "Set TEST_DINO_MODEL=1 to test pretrained DINO"
    )
    def test_dino_model(self):
        # Optional integration test with pretrained weights.
        device = choose_device("cpu", torch)

        model = load_dino_model(device)

        self.assertFalse(model.training)

        image = torch.zeros(
            1, 3, 256, 256,
            dtype=torch.float32,
            device=device
        )

        with torch.inference_mode():
            embedding = model(image)

        self.assertEqual(tuple(embedding.shape), (1, 384))

        self.assertTrue(
            torch.isfinite(embedding).all().item()
        )


if __name__ == "__main__":
    unittest.main()