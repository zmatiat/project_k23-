#!/usr/bin/env python3
"""Extract DINO v1 embeddings and run LightGlue-SIFT matching."""

import argparse
import csv
from pathlib import Path
import sys
from time import perf_counter

import numpy as np


RECORD_WIDTH = 132


def read_catalog(cache_dir):
    #validate and read images.tsv into a dict of image_id -> (path, width, height, start, count)
    #also each row starts at the expected start index, and the next row's start is the previous row's start + count
    catalog = {}
    expected_start = 0
    with (cache_dir / "images.tsv").open(encoding="utf-8", newline="") as stream:
        for line_number, row in enumerate(csv.reader(stream, delimiter="\t"), 1):
            if len(row) != 6:
                raise ValueError(f"images.tsv line {line_number} must have six fields")
            image_id, path, width, height, start, count = row
            if image_id in catalog:
                raise ValueError(f"Duplicate image ID in images.tsv: {image_id}")
            width, height, start, count = map(int, (width, height, start, count))
            if width <= 0 or height <= 0 or start != expected_start or count < 0:
                raise ValueError(f"Invalid image metadata at images.tsv line {line_number}")
            catalog[image_id] = (cache_dir / path, width, height, start, count)
            expected_start += count
    return catalog


def read_pairs(path, catalog):
    #pairs.tsv has three fields: query_id, target_id, rank. Validate that both IDs exist in the catalog and return a list of (query_id, target_id, rank) tuples.
    pairs = []
    with path.open(encoding="utf-8", newline="") as stream:
        for line_number, row in enumerate(csv.reader(stream, delimiter="\t"), 1):
            if len(row) != 3:
                raise ValueError(f"pairs.tsv line {line_number} must have three fields")
            query_id, target_id, rank = row
            if query_id not in catalog or target_id not in catalog:
                raise ValueError(f"Unknown image ID in pairs.tsv line {line_number}")
            pairs.append((query_id, target_id, int(rank)))
    return pairs


def choose_device(requested, torch):
    #autoselect device if requested is "auto", otherwise validate that the requested device is available and return a torch.device object.
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    return torch.device(requested)


def parse_args():
    parser = argparse.ArgumentParser(
        description="DINO feature extraction and LightGlue matching"
    )

    subparsers = parser.add_subparsers(
        dest="command",
        required=True
    )

    # DINO embedding extraction.
    dino_parser = subparsers.add_parser(
        "dino",
        help="Extract DINO v1 image embeddings"
    )

    dino_parser.add_argument(
        "--cache", type=Path, required=True
    )

    dino_parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto"
    )

    dino_parser.add_argument(
        "--batch-size",
        type=int,
        default=32
    )

    # LightGlue matching.
    lightglue_parser = subparsers.add_parser(
        "lightglue",
        help="Run LightGlue-SIFT matching"
    )

    lightglue_parser.add_argument(
        "--cache", type=Path, required=True
    )

    lightglue_parser.add_argument(
        "--pairs", type=Path, required=True
    )

    lightglue_parser.add_argument(
        "--out", type=Path, required=True
    )

    lightglue_parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto"
    )

    lightglue_parser.add_argument(
        "--lightglue-path", type=Path
    )

    args = parser.parse_args()

    if args.command == "dino" and args.batch_size <= 0:
        parser.error("--batch-size must be positive")

    return args


def run_lightglue(args):
    catalog = read_catalog(args.cache)
    pairs = read_pairs(args.pairs, catalog)
    #openthe local.f32 file as a memory-mapped numpy array of shape (record_count, RECORD_WIDTH) and dtype float32. 
    #validate that the file size is a multiple of the record size and that the number of records matches the expected count from the catalog.
    feature_path = args.cache / "local.f32"
    record_bytes = RECORD_WIDTH * np.dtype("<f4").itemsize
    feature_bytes = feature_path.stat().st_size
    if feature_bytes % record_bytes:
        raise ValueError("local.f32 size is not a whole number of feature records")
    record_count = feature_bytes // record_bytes
    expected_records = sum(count for _, _, _, _, count in catalog.values())
    if record_count != expected_records:
        raise ValueError(
            f"local.f32 has {record_count} records, expected {expected_records}"
        )
    features = (
        np.memmap(feature_path, dtype="<f4", mode="r",
                  shape=(record_count, RECORD_WIDTH))
        if record_count
        else np.empty((0, RECORD_WIDTH), dtype="<f4")
    )
    #allow overriding the LightGlue import path for testing purposes. If args.lightglue_path is provided, insert it at the beginning of sys.path.
    if args.lightglue_path:
        sys.path.insert(0, str(args.lightglue_path.resolve()))

    import torch
    from lightglue import LightGlue

    device = choose_device(args.device, torch)
    matcher = LightGlue(features="sift").eval().to(device)

    def load_features(image_id):
        #build a dictionary that light expects .
        #coolumns are: x, y, scale, orientation, descriptor[128]
        _, width, height, start, count = catalog[image_id]
        rows = torch.from_numpy(features[start : start + count].copy())
        return {
            "keypoints": rows[None, :, :2].to(device),
            "scales": rows[None, :, 2].to(device),
            "oris": rows[None, :, 3].to(device),
            "descriptors": rows[None, :, 4:].to(device),
            "image_size": torch.tensor([[width, height]], dtype=torch.float32, device=device),
        }
    #first call triggers CUDA kernel compilation, so run one pair first to avoid timing that overhead in the results.
    if device.type == "cuda":
        for query_id, target_id, _ in pairs:
            query = load_features(query_id)
            target = load_features(target_id)
            if query["keypoints"].shape[1] and target["keypoints"].shape[1]:
                with torch.inference_mode():
                    matcher({"image0": query, "image1": target})
                torch.cuda.synchronize(device)
                break

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8", newline="") as output:
        writer = csv.writer(output, delimiter="\t", lineterminator="\n")
        for query_id, target_id, _ in pairs:
            query = load_features(query_id)
            target = load_features(target_id)
            #lightglue will crash if either image has zero keypoints
            #so handle that case separately and return an empty match list with zero elapsed time
            if query["keypoints"].shape[1] == 0 or target["keypoints"].shape[1] == 0:
                matches = []
                elapsed_ms = 0.0
            else:
                #perform the matching but also time it. Use torch.inference_mode() to avoid tracking gradients and synchronize 
                #the cuda device before and after to get accurate timing
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                start_time = perf_counter()
                with torch.inference_mode():
                    result = matcher({"image0": query, "image1": target})
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                elapsed_ms = (perf_counter() - start_time) * 1000.0
                matches = result["matches"][0].cpu().tolist()
            writer.writerow(
                [query_id, target_id, len(matches), f"{elapsed_ms:.9g}"]
                + [index for pair in matches for index in pair]
            )


def build_dino_transform():
    """Create the image preprocessing pipeline for DINO v1."""

    from torchvision import transforms
    from torchvision.transforms import InterpolationMode

    return transforms.Compose([

        # Resize directly to 256x256 without cropping.
        transforms.Resize(
            (256, 256),
            interpolation=InterpolationMode.BICUBIC,
            antialias=True
        ),

        # Convert RGB pixels to a float tensor in [0, 1].
        transforms.ToTensor(),

        # Apply ImageNet normalization.
        transforms.Normalize(
            mean=(0.485, 0.456, 0.406),
            std=(0.229, 0.224, 0.225)
        )
    ])


def load_dino_image(image_path, transform):
    """Load an image as RGB and apply DINO preprocessing."""

    from PIL import Image

    if not image_path.is_file():
        raise FileNotFoundError(
            f"Image file does not exist: {image_path}"
        )

    with Image.open(image_path) as image:

        # DINO expects three RGB channels.
        rgb_image = image.convert("RGB")

        # Return a tensor with shape (3, 256, 256).
        return transform(rgb_image)

def load_dino_model(device):
    """Load the official pretrained DINO v1 ViT-S/16 model."""

    import torch

    model = torch.hub.load(
        "facebookresearch/dino:main",
        "dino_vits16",
        pretrained=True
    )

    # Set the model to evaluation mode.
    model.eval()

    # Move the model to the selected device.
    model = model.to(device)

    return model

def run_dino(args):
    # DINO extraction will be implemented in the next step.
    raise NotImplementedError("DINO extraction is not implemented yet")


def main():
    args = parse_args()

    if args.command == "dino":
        run_dino(args)

    elif args.command == "lightglue":
        run_lightglue(args)


if __name__ == "__main__":
    main()
