#!/usr/bin/env python3

import argparse
from pathlib import Path
import numpy as np


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_manifest(cache, max_keypoints):
    rows = []
    ids = set()
    offset = 0

    with (cache / "images.tsv").open(encoding="utf-8") as stream:
        for line_num, line in enumerate(stream, 1):

            fields = line.rstrip("\n").split("\t")

            require(len(fields) == 6,
                    f"Invalid fields at line {line_num}")

            image_id, path = fields[:2]
            width, height, start, count = map(int, fields[2:])

            # Check image metadata.
            require(image_id and image_id not in ids,
                    f"Invalid or duplicate ID: {image_id}")

            require(path and width > 0 and height > 0,
                    f"Invalid metadata: {image_id}")

            # Check contiguous feature offsets.
            require(start == offset,
                    f"Invalid offset: {image_id}")

            require(0 <= count <= max_keypoints,
                    f"Invalid keypoint count: {image_id}")

            # MIRFlickr images must have valid features.
            if image_id.startswith("mirflickr/"):
                require(count > 0,
                        f"Empty distractor: {image_id}")

            ids.add(image_id)
            rows.append((image_id, start, count))
            offset += count

    require(rows, "Empty images.tsv")

    return rows, offset


def matrix(cache, name, rows, cols):

    path = cache / name

    size = path.stat().st_size
    expected = rows * cols * 4

    # Check binary file size.
    require(size == expected,
            f"{name}: {size} bytes, expected {expected}")

    # Read little-endian float32 values.
    data = np.fromfile(path, dtype="<f4").reshape(rows, cols)

    # Reject NaN and infinity.
    require(np.isfinite(data).all(),
            f"{name}: NaN or infinity")

    print(f"{name}: {rows} x {cols}, {size} bytes")

    return data


def check_norms(label, data, expected=1.0):

    if len(data) == 0:
        return

    norms = np.linalg.norm(data, axis=1)

    require(
        np.allclose(norms, expected, rtol=0, atol=1e-5),
        f"Invalid {label} L2 normalization"
    )

    print(f"{label} L2 norms: "
          f"{norms.min():.7f} to {norms.max():.7f}")


def recompute_bovw(descriptors, centers):

    # Independently recompute the BoVW histogram.
    hist = np.zeros(len(centers), dtype=np.float64)

    for start in range(0, len(descriptors), 16):

        block = descriptors[start:start + 16]

        diff = block[:, None, :] - centers[None, :, :]

        distances = np.einsum("ijk,ijk->ij", diff, diff)

        nearest = np.argmin(distances, axis=1)

        hist += np.bincount(nearest, minlength=len(centers))

    if len(descriptors):
        hist /= np.linalg.norm(hist)

    return hist


def check_cache(cache, vocab_size, max_keypoints, expected_images):

    rows, total = read_manifest(cache, max_keypoints)

    n = len(rows)

    if expected_images is not None:
        require(n == expected_images,
                f"Expected {expected_images} images, found {n}")

    print(f"images.tsv: {n} images, {total} keypoints")

    # Read all binary cache files.
    local = matrix(cache, "local.f32", total, 132)
    vocab = matrix(cache, "vocab.f32", vocab_size, 128)
    bovw = matrix(cache, "bovw.f32", n, vocab_size)
    dino = matrix(cache, "dino.f32", n, 384)

    # Validate keypoint metadata.
    require((local[:, 2] > 0).all(),
            "Invalid keypoint scale")

    require(
        (local[:, 3] >= 0).all()
        and (local[:, 3] <= 2 * np.pi + 1e-6).all(),
        "Invalid keypoint angle"
    )

    # Extract the 128 RootSIFT descriptor values.
    descriptors = local[:, 4:]

    require((descriptors >= 0).all(),
            "Negative RootSIFT component")

    require((vocab >= 0).all(),
            "Negative vocabulary value")

    require((bovw >= 0).all(),
            "Negative BoVW value")

    # Check L2 normalization.
    check_norms("RootSIFT", descriptors)

    expected_norms = np.array([
        int(m > 0) for _, _, m in rows
    ])

    check_norms("BoVW", bovw, expected_norms)
    check_norms("DINO", dino)

    # Verify BoVW histogram correctness and image order.
    centers = vocab.astype(np.float64)

    for i, (image_id, start, count) in enumerate(rows):

        expected = recompute_bovw(
            descriptors[start:start + count],
            centers
        )

        require(
            np.allclose(bovw[i], expected,
                        atol=1e-6, rtol=1e-5),
            f"BoVW mismatch for {image_id}"
        )

    print(f"BoVW histograms verified for all {n} images.")
    print("CACHE CHECKS PASSED")


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--vocab", type=int, default=256)
    parser.add_argument("--max-keypoints", type=int, default=500)
    parser.add_argument("--expected-images", type=int)

    args = parser.parse_args()

    try:
        check_cache(
            args.cache,
            args.vocab,
            args.max_keypoints,
            args.expected_images
        )

    except (OSError, ValueError) as error:
        raise SystemExit(f"FAIL: {error}") from error