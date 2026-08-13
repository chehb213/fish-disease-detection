"""
generate_demo_images.py — Writes a few sample synthetic images to disk per
class purely so you can *look* at what the demo generator produces (open
the PNGs in demo_samples/) before running any training.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

import random
from data import DEMO_CLASSES, _synthetic_image

out_dir = Path("demo_samples")
out_dir.mkdir(exist_ok=True)

for label in DEMO_CLASSES:
    for i in range(3):
        rng = random.Random(hash(label) % 10_000 + i)
        img = _synthetic_image(label, rng)
        img.save(out_dir / f"{label}_{i}.png")

print(f"Saved sample images to {out_dir}/")
