import os
import unittest
from argparse import Namespace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

from neural import (
    run_dino,
    load_dino_model,
    load_dino_image,
    build_dino_transform,
)


class FakeDinoModel:
    """Return predictable embeddings for testing."""

    def __init__(self):
        self.batch_sizes = []

    def __call__(self, batch):
        batch_size = batch.shape[0]

        self.batch_sizes.append(batch_size)

        embeddings = torch.zeros(
            batch_size,
            384,
            dtype=torch.float32,
            device=batch.device
        )

        # Identify the dominant RGB channel of each image.
        channels = batch.mean(dim=(2, 3)).argmax(dim=1)

        # Each embedding has an initial L2 norm of 5.
        for i in range(batch_size):
            embeddings[i, channels[i]] = 3.0
            embeddings[i, 383] = -4.0

        return embeddings


class TestDinoEmbeddings(unittest.TestCase):

    def setUp(self):
        # Create a temporary cache directory.
        self.temp_dir = TemporaryDirectory()
        self.cache = Path(self.temp_dir.name)

        # Create three images in a deliberately chosen order.
        self.images = [
            ("image_c", (0, 0, 255)),
            ("image_a", (255, 0, 0)),
            ("image_b", (0, 255, 0))
        ]

        self.paths = []

        manifest_path = self.cache / "images.tsv"

        with manifest_path.open("w", encoding="utf-8") as f:

            for image_id, color in self.images:

                path = self.cache / f"{image_id}.png"

                image = Image.new("RGB", (320, 240), color)
                image.save(path)

                self.paths.append(path)

                f.write(
                    f"{image_id}\t{path}\t320\t240\t0\t0\n"
                )

        self.args = Namespace(
            cache=self.cache,
            device="cpu",
            batch_size=2
        )

    def tearDown(self):
        self.temp_dir.cleanup()

    def run_with_fake_model(self):
        # Replace the real model with predictable outputs.
        model = FakeDinoModel()

        with patch("neural.load_dino_model", return_value=model):
            run_dino(self.args)

        return model

    def read_embeddings(self):
        # Read the generated binary file.
        path = self.cache / "dino.f32"

        return np.fromfile(
            path,
            dtype="<f4"
        ).reshape(-1, 384)

    def test_batch_processing(self):
        # Three images with batch size two produce two batches.
        model = self.run_with_fake_model()

        self.assertEqual(model.batch_sizes, [2, 1])

    def test_binary_file_size(self):
        self.run_with_fake_model()

        path = self.cache / "dino.f32"

        self.assertTrue(path.is_file())

        expected_bytes = 3 * 384 * 4

        self.assertEqual(
            path.stat().st_size,
            expected_bytes
        )

    def test_embedding_dimensions(self):
        self.run_with_fake_model()

        embeddings = self.read_embeddings()

        self.assertEqual(
            embeddings.shape,
            (3, 384)
        )

        self.assertTrue(
            np.isfinite(embeddings).all()
        )

    def test_l2_normalization(self):
        self.run_with_fake_model()

        embeddings = self.read_embeddings()

        norms = np.linalg.norm(
            embeddings,
            axis=1
        )

        np.testing.assert_allclose(
            norms,
            np.ones(3),
            atol=1e-6
        )

    def test_image_order(self):
        # The output must follow images.tsv order.
        self.run_with_fake_model()

        embeddings = self.read_embeddings()

        expected = np.zeros(
            (3, 384),
            dtype=np.float32
        )

        # Blue image.
        expected[0, 2] = 0.6

        # Red image.
        expected[1, 0] = 0.6

        # Green image.
        expected[2, 1] = 0.6

        # Negative embedding values must be preserved.
        expected[:, 383] = -0.8

        np.testing.assert_allclose(
            embeddings,
            expected,
            atol=1e-6
        )

    def test_batch_larger_than_dataset(self):
        self.args.batch_size = 32

        model = self.run_with_fake_model()

        self.assertEqual(
            model.batch_sizes,
            [3]
        )

    def test_invalid_batch_size(self):
        self.args.batch_size = 0

        with self.assertRaises(ValueError):
            run_dino(self.args)

    def test_empty_catalog(self):
        manifest_path = self.cache / "images.tsv"

        manifest_path.write_text("", encoding="utf-8")

        with self.assertRaises(ValueError):
            run_dino(self.args)

    def test_missing_image(self):
        # Remove the last image so extraction fails
        # after the first batch has already been processed.
        self.paths[-1].unlink()

        with self.assertRaises(FileNotFoundError):
            self.run_with_fake_model()

        # An incomplete output file must not remain.
        self.assertFalse(
            (self.cache / "dino.f32").exists()
        )

        self.assertEqual(
            list(self.cache.glob("dino_*.tmp")),
            []
        )

    def test_preserve_existing_output(self):
        # Existing output must survive a failed extraction.
        output_path = self.cache / "dino.f32"

        previous_content = b"previous cache"

        output_path.write_bytes(previous_content)

        self.paths[-1].unlink()

        with self.assertRaises(FileNotFoundError):
            self.run_with_fake_model()

        self.assertEqual(
            output_path.read_bytes(),
            previous_content
        )

    def test_zero_embedding_rejected(self):

        def zero_model(batch):
            return torch.zeros(
                batch.shape[0], 384,
                device=batch.device
            )

        with patch(
            "neural.load_dino_model",
            return_value=zero_model
        ):
            with self.assertRaises(RuntimeError):
                run_dino(self.args)

    def test_invalid_embedding_dimensions(self):

        def invalid_model(batch):
            return torch.ones(
                batch.shape[0], 128,
                device=batch.device
            )

        with patch(
            "neural.load_dino_model",
            return_value=invalid_model
        ):
            with self.assertRaises(RuntimeError):
                run_dino(self.args)

    @unittest.skipUnless(
        os.environ.get("TEST_DINO_MODEL") == "1",
        "Set TEST_DINO_MODEL=1 to test pretrained DINO"
    )
    def test_real_dino_embeddings(self):
        # Compare batched extraction with individual inference.
        model = load_dino_model(torch.device("cpu"))

        with patch(
            "neural.load_dino_model",
            return_value=model
        ):
            run_dino(self.args)

        embeddings = self.read_embeddings()

        transform = build_dino_transform()

        expected = []

        with torch.inference_mode():

            for path in self.paths:

                image = load_dino_image(path, transform)

                embedding = model(image.unsqueeze(0))

                embedding = torch.nn.functional.normalize(
                    embedding,
                    p=2,
                    dim=1
                )

                expected.append(
                    embedding[0].cpu().numpy()
                )

        expected = np.stack(expected)

        np.testing.assert_allclose(
            embeddings,
            expected,
            rtol=1e-4,
            atol=1e-5
        )


if __name__ == "__main__":
    unittest.main()