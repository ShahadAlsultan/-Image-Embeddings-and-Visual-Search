"""
Day 4 - Image Embeddings and Visual Search
Builds a small local "furniture" image collection from the public CIFAR-100
dataset (Hugging Face `datasets`), which happens to include exact furniture
fine-grained labels: bed, chair, couch, table, wardrobe.

Run standalone:
    python data_prep.py

Produces:
    data/images/<category>/<id>.png
    data/metadata.csv   (filename, category, filepath)
"""

import csv
import os

from datasets import load_dataset
from PIL import Image

FURNITURE_CLASSES = ["bed", "chair", "couch", "table", "wardrobe"]
IMAGES_PER_CLASS = 24
OUT_DIR = os.path.join(os.path.dirname(__file__), "data")
IMAGES_DIR = os.path.join(OUT_DIR, "images")
METADATA_PATH = os.path.join(OUT_DIR, "metadata.csv")
UPSCALE_SIZE = (160, 160)  # CIFAR-100 images are 32x32; upscale for easier viewing


def build_dataset():
    os.makedirs(IMAGES_DIR, exist_ok=True)

    ds = load_dataset("uoft-cs/cifar100", split="train")
    fine_label_names = ds.features["fine_label"].names
    class_to_idx = {name: fine_label_names.index(name) for name in FURNITURE_CLASSES}

    rows = []
    counts = {name: 0 for name in FURNITURE_CLASSES}

    for example in ds:
        label_idx = example["fine_label"]
        category = fine_label_names[label_idx]
        if category not in class_to_idx:
            continue
        if counts[category] >= IMAGES_PER_CLASS:
            continue

        img = example["img"].convert("RGB").resize(UPSCALE_SIZE, Image.LANCZOS)
        category_dir = os.path.join(IMAGES_DIR, category)
        os.makedirs(category_dir, exist_ok=True)

        filename = f"{category}_{counts[category]:03d}.png"
        filepath = os.path.join(category_dir, filename)
        img.save(filepath)

        rows.append(
            {
                "filename": filename,
                "category": category,
                "filepath": os.path.relpath(filepath, OUT_DIR),
            }
        )
        counts[category] += 1

        if all(c >= IMAGES_PER_CLASS for c in counts.values()):
            break

    with open(METADATA_PATH, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["filename", "category", "filepath"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"Saved {len(rows)} images across {len(FURNITURE_CLASSES)} categories to {IMAGES_DIR}")
    print(f"Metadata written to {METADATA_PATH}")
    return rows


if __name__ == "__main__":
    build_dataset()
