# Image Embeddings and Visual Search

A small project demonstrating image embedding generation and visual similarity search:

- Generating image embeddings with a pretrained CLIP-style model.
- Inspecting embedding dimensions and values.
- Computing cosine similarity between images.
- Retrieving visually similar images from a collection using a vector index.
- Filtering retrieval results by category/metadata.

## Setup

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Run

```powershell
python run_exercises.py
```

The first run downloads the public CIFAR-100 dataset via Hugging Face `datasets` and builds a small furniture
image collection (bed, chair, couch, table, wardrobe — 24 images each) under `data/images/<category>/`, plus
`data/metadata.csv`. Later runs reuse the cached files.

Results print to the terminal, and every figure (similarity comparisons, retrieval results, filtered results)
is saved as a PNG under `outputs/`.

## Results

**Cosine similarity — same category vs. different category**

![Same category](outputs/exercise3_same_category.png)
![Different category](outputs/exercise3_different_category.png)

**Retrieval — image query and text query**

![Image query](outputs/exercise4_image_query.png)
![Text query](outputs/exercise4_text_query.png)

**Category/metadata filtering**

![Unfiltered](outputs/exercise5_unfiltered.png)
![Filtered to bed](outputs/exercise5_filter_bed.png)
![Filtered to table](outputs/exercise5_filter_table.png)

## Contents

- `data_prep.py` — builds the local furniture image collection + metadata from CIFAR-100.
- `embeddings_utils.py` — CLIP model loading (`open_clip`, ViT-B/32), image/text embedding, cosine similarity,
  and a small FAISS-backed `VectorIndex` with metadata filtering.
- `run_exercises.py` — runs the full pipeline end-to-end: embedding generation, inspection, similarity
  comparisons, retrieval, and metadata filtering.
- `outputs/` — saved result figures from the last run.
