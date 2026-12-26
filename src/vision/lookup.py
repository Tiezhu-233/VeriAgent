"""Local gallery. A near match is a lead and can never by itself establish identity."""

import json
from pathlib import Path

from PIL import Image, ImageOps

from src.data.manifest import digest


def signature(path):
    with Image.open(path) as source:
        im = ImageOps.exif_transpose(source).convert("RGB").resize((9, 8))
        pixels = (
            list(im.getdata())
            if not hasattr(im, "get_flattened_data")
            else list(im.get_flattened_data())
        )
        bits = 0
        for y in range(8):
            for x in range(8):
                pos = y * 9 + x
                bits = (bits << 1) | int(sum(pixels[pos]) > sum(pixels[pos + 1]))
        return bits, pixels


class Gallery:
    def __init__(self, path):
        path = Path(path)
        self.entries = []
        for item in json.loads(path.read_text(encoding="utf8")):
            file = path.parent / item["image"]
            self.entries.append((item, signature(file), digest(file)))

    def lookup(self, path):
        bits, rgb = signature(path)
        checksum = digest(path)
        matches = []
        for item, (other, pixels), ref in self.entries:
            distance = (bits ^ other).bit_count()
            error = sum(abs(x - y) for pair in zip(rgb, pixels) for x, y in zip(*pair)) / (
                216 * 255
            )
            score = 1 - 0.5 * (distance / 64 + error)
            if score >= 0.90:
                matches.append(
                    {
                        **item,
                        "match_score": score,
                        "confirmed": ref == checksum
                        or checksum in item.get("verified_derivatives", []),
                    }
                )
        return sorted(matches, key=lambda m: m["match_score"], reverse=True)
