"""
Day 4 - Image Embeddings and Visual Search
Plain Python script version (no notebook) that runs all 5 practical exercises
and saves every figure as a PNG file under outputs/.

Run:
    python run_exercises.py
"""

import os

import matplotlib
matplotlib.use("Agg")  # no display needed, just save PNG files
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from data_prep import build_dataset, OUT_DIR, METADATA_PATH
from embeddings_utils import VectorIndex, cosine_similarity, embed_images, embed_text

SCRIPT_DIR = os.path.dirname(__file__)
OUTPUTS_DIR = os.path.join(SCRIPT_DIR, "outputs")


def save_pair_figure(metadata_df, embeddings, i, j, title, filename):
    sim = float(cosine_similarity(embeddings[i], embeddings[j])[0, 0])
    fig, axes = plt.subplots(1, 2, figsize=(5, 3.6))
    for ax, idx in zip(axes, [i, j]):
        ax.imshow(Image.open(metadata_df.iloc[idx]["filepath"]))
        ax.set_title(metadata_df.iloc[idx]["category"], fontsize=11, pad=10)
        ax.axis("off")
    fig.suptitle(f"{title}\ncosine similarity = {sim:.4f}", fontsize=12)
    fig.subplots_adjust(top=0.72, bottom=0.03, left=0.03, right=0.97, wspace=0.15)
    fig.savefig(os.path.join(OUTPUTS_DIR, filename), dpi=150)
    plt.close(fig)
    return sim


def save_results_figure(results, title, filename):
    fig, axes = plt.subplots(1, len(results), figsize=(3 * len(results), 3.8))
    if len(results) == 1:
        axes = [axes]
    for ax, r in zip(axes, results):
        ax.imshow(Image.open(r["filepath"]))
        ax.set_title(f"{r['category']}\n{r['score']:.3f}", fontsize=11, pad=10)
        ax.axis("off")
    fig.suptitle(title, fontsize=13)
    fig.subplots_adjust(top=0.72, bottom=0.03, left=0.02, right=0.98, wspace=0.1)
    fig.savefig(os.path.join(OUTPUTS_DIR, filename), dpi=150)
    plt.close(fig)


def main():
    os.makedirs(OUTPUTS_DIR, exist_ok=True)

    # --- Setup: build the furniture image collection if needed ---
    if not os.path.exists(METADATA_PATH):
        build_dataset()

    metadata_df = pd.read_csv(METADATA_PATH)
    metadata_df["filepath"] = metadata_df["filepath"].apply(lambda p: os.path.join(OUT_DIR, p))
    print("Images per category:")
    print(metadata_df.groupby("category").size())
    print()

    # --- Exercise 1: generate embeddings ---
    print("=== Exercise 1: generate embeddings ===")
    filepaths = metadata_df["filepath"].tolist()
    embeddings = embed_images(filepaths)
    np.save(os.path.join(OUT_DIR, "embeddings.npy"), embeddings)
    print(f"Generated {embeddings.shape[0]} embeddings of dimension {embeddings.shape[1]}")
    print()

    # --- Exercise 2: inspect embeddings ---
    print("=== Exercise 2: inspect embedding dimensions and values ===")
    print("Shape:", embeddings.shape)
    print("Dtype:", embeddings.dtype)
    print("First 10 values of embedding[0]:", embeddings[0][:10])
    print("Per-vector L2 norm (first 10, should all be ~1.0):", np.linalg.norm(embeddings, axis=1)[:10])
    print("Value range across all embeddings: [{:.4f}, {:.4f}]".format(embeddings.min(), embeddings.max()))
    print("Mean absolute value:", np.mean(np.abs(embeddings)))
    print()

    # --- Exercise 3: cosine similarity, similar vs dissimilar ---
    print("=== Exercise 3: cosine similarity (similar vs dissimilar) ===")
    chair_idxs = metadata_df.index[metadata_df["category"] == "chair"].tolist()
    wardrobe_idxs = metadata_df.index[metadata_df["category"] == "wardrobe"].tolist()

    same_sim = save_pair_figure(
        metadata_df, embeddings, chair_idxs[0], chair_idxs[1],
        "Same category (chair vs chair)", "exercise3_same_category.png",
    )
    diff_sim = save_pair_figure(
        metadata_df, embeddings, chair_idxs[0], wardrobe_idxs[0],
        "Different category (chair vs wardrobe)", "exercise3_different_category.png",
    )
    print(f"Same-category similarity:      {same_sim:.4f}  -> outputs/exercise3_same_category.png")
    print(f"Different-category similarity: {diff_sim:.4f}  -> outputs/exercise3_different_category.png")
    print()

    # --- Exercise 4: retrieve similar images using query embeddings ---
    print("=== Exercise 4: retrieve similar images ===")
    metadata_records = metadata_df.to_dict(orient="records")
    index = VectorIndex(embeddings, metadata_records)

    query_idx = metadata_df.index[metadata_df["category"] == "couch"][0]
    image_results = index.search(embeddings[query_idx], top_k=5)
    save_results_figure(
        image_results,
        f"Image query: {metadata_df.iloc[query_idx]['filename']}",
        "exercise4_image_query.png",
    )
    print(f"Image query results ({metadata_df.iloc[query_idx]['filename']}):")
    for r in image_results:
        print(f"  {r['category']:<10} score={r['score']:.3f}")
    print("  -> outputs/exercise4_image_query.png")

    text_query_embedding = embed_text(["a wooden table"])[0]
    text_results = index.search(text_query_embedding, top_k=5)
    save_results_figure(text_results, "Text query: 'a wooden table'", "exercise4_text_query.png")
    print("Text query results ('a wooden table'):")
    for r in text_results:
        print(f"  {r['category']:<10} score={r['score']:.3f}")
    print("  -> outputs/exercise4_text_query.png")
    print()

    # --- Exercise 5: category / metadata filtering ---
    print("=== Exercise 5: category and metadata filtering ===")
    unfiltered = index.search(text_query_embedding, top_k=5)
    save_results_figure(unfiltered, "Text query: 'a wooden table' (no filter)", "exercise5_unfiltered.png")
    print("No filter:", [(r["category"], round(r["score"], 3)) for r in unfiltered])

    filtered_bed = index.search(text_query_embedding, top_k=5, category="bed")
    save_results_figure(
        filtered_bed, "Text query: 'a wooden table' (category = 'bed')", "exercise5_filter_bed.png"
    )
    print("Filter=bed:  ", [(r["category"], round(r["score"], 3)) for r in filtered_bed])

    filtered_table = index.search(text_query_embedding, top_k=5, category="table")
    save_results_figure(
        filtered_table, "Text query: 'a wooden table' (category = 'table')", "exercise5_filter_table.png"
    )
    print("Filter=table:", [(r["category"], round(r["score"], 3)) for r in filtered_table])
    print()
    print(f"All figures saved to: {OUTPUTS_DIR}")


if __name__ == "__main__":
    main()
