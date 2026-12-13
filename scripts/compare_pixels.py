#!/usr/bin/env python3
"""Compare two decoded screenshots without alignment, resizing, or tolerance."""

import argparse
import hashlib
import json
import struct
from pathlib import Path

try:
    from PIL import Image, ImageChops, ImageOps
except ImportError:
    print(json.dumps({"status": "error", "message": "Run with a Python environment that has Pillow."}))
    raise SystemExit(2)


def png_cicp(stream):
    # Pillow may drop this public PNG chunk. It precedes the image data.
    stream.seek(8)
    while True:
        header = stream.read(8)
        if len(header) != 8:
            raise ValueError("Incomplete PNG chunk header")
        length, tag = struct.unpack(">I4s", header)
        if tag == b"cICP":
            payload = stream.read(4)
            if length != 4 or len(payload) != 4:
                raise ValueError("Invalid PNG cICP chunk")
            return payload.hex()
        if tag in {b"IDAT", b"IEND"}:
            return None
        stream.seek(length + 4, 1)  # Skip the payload and its CRC.


def color_encoding(image):
    # Preserve color-space distinctions even when the decoded samples are equal.
    profile = image.info.get("icc_profile")
    if profile:
        return ("ICC", hashlib.sha256(profile).hexdigest())

    if image.format == "PNG" and "srgb" not in image.info:
        gamma = image.info.get("gamma")
        primaries = image.info.get("chromaticity")
        if gamma is not None or primaries is not None:
            return ("PNG gamma/chromaticity", gamma, primaries)

    return ("sRGB",)


def load_image(path):
    with path.open("rb") as stream:
        header = stream.read(25)
        with Image.open(stream) as image:
            if image.format not in {"PNG", "JPEG", "WEBP", "GIF"}:
                raise ValueError(f"{path}: unsupported image format {image.format}")
            if getattr(image, "n_frames", 1) != 1:
                raise ValueError(f"{path}: provide a single static frame")
            if image.format == "PNG" and (len(header) < 25 or header[24] > 8):
                raise ValueError(f"{path}: only PNGs up to 8 bits per channel are supported")
            if image.mode not in {"1", "L", "LA", "P", "RGB", "RGBA"}:
                raise ValueError(f"{path}: unsupported image mode {image.mode}")

            image.load()
            encoding = color_encoding(image)
            rgba = ImageOps.exif_transpose(image).convert("RGBA")
            if image.format == "PNG":
                cicp = png_cicp(stream)
                if cicp is not None:
                    encoding = ("cICP", cicp, encoding)
            return rgba, encoding


def save_diff(path, reference, mask):
    background = ImageOps.grayscale(reference).point(lambda value: value // 3)
    marked = background.convert("RGB")
    marked.paste((255, 0, 128), mask=mask.point([0] + [255] * 255))
    marked.save(path, format="PNG")


def compare(reference_path, rendered_path, diff_path):
    reference, reference_encoding = load_image(reference_path)
    rendered, rendered_encoding = load_image(rendered_path)
    if reference.size != rendered.size:
        return 1, {
            "status": "size_mismatch",
            "reference_size": reference.size,
            "rendered_size": rendered.size,
        }
    if reference_encoding != rendered_encoding:
        return 2, {
            "status": "color_encoding_mismatch",
            "reference_encoding": reference_encoding,
            "rendered_encoding": rendered_encoding,
        }

    delta = ImageChops.difference(reference, rendered)
    red, green, blue, alpha = delta.split()
    rgb_delta = ImageChops.lighter(ImageChops.lighter(red, green), blue)
    mask = ImageChops.lighter(rgb_delta, alpha)

    total = reference.width * reference.height
    different = total - mask.histogram()[0]
    report = {
        "status": "mismatch" if different else "match",
        "size": reference.size,
        "color_encoding": reference_encoding,
        "total_pixels": total,
        "different_pixels": different,
        "different_percent": 100 * different / total,
        "max_channel_delta": mask.getextrema()[1],
        # Origin is top-left, with right and bottom edges excluded.
        "difference_bbox": mask.getbbox(),
    }
    if diff_path is not None:
        for input_path in (reference_path, rendered_path):
            if diff_path.exists() and diff_path.samefile(input_path):
                raise ValueError("The diff path must be separate from both input images")
        save_diff(diff_path, reference, mask)
        report["diff_image"] = str(diff_path)

    return int(different > 0), report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("rendered", type=Path)
    parser.add_argument("--diff", type=Path, help="Write a PNG that highlights unequal pixels")
    args = parser.parse_args()

    try:
        status, report = compare(args.reference, args.rendered, args.diff)
    except (OSError, ValueError, Image.DecompressionBombError) as error:
        status, report = 2, {"status": "error", "message": str(error)}
    print(json.dumps(report))
    return status


if __name__ == "__main__":
    raise SystemExit(main())
