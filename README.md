# Day 4 — Image Embeddings and Visual Search

Zory AI Intern Technical Learning Roadmap.

## Setup

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Run

Open `Day4_Image_Embeddings_Visual_Search.ipynb` in Jupyter / VS Code and run all cells top to bottom.

The first run calls `data_prep.build_dataset()`, which downloads the public CIFAR-100 dataset via Hugging Face
`datasets` and saves a small furniture subset (bed, chair, couch, table, wardrobe — 24 images each) to
`data/images/<category>/` plus `data/metadata.csv`. Later runs reuse the cached files.

## Contents

- `data_prep.py` — builds the local furniture image collection + metadata from CIFAR-100.
- `embeddings_utils.py` — CLIP model loading (`open_clip`, ViT-B/32), image/text embedding, cosine similarity,
  and a small FAISS-backed `VectorIndex` with metadata filtering.
- `Day4_Image_Embeddings_Visual_Search.ipynb` — walks through all five practical exercises from the roadmap.
