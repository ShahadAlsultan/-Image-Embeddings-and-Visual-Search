"""
Helper functions for Day 4 exercises: loading a pretrained CLIP-style model,
generating image/text embeddings, cosine similarity, and a FAISS-backed
vector index with metadata filtering.
"""

import numpy as np
import torch
import open_clip
from PIL import Image

MODEL_NAME = "ViT-B-32-quickgelu"  # matches the activation function OpenAI's "openai" weights were trained with
PRETRAINED = "openai"

_device = "cuda" if torch.cuda.is_available() else "cpu"
_model = None
_preprocess = None
_tokenizer = None


def get_model():
    """Lazily load the pretrained CLIP model, preprocessing transform, and tokenizer."""
    global _model, _preprocess, _tokenizer
    if _model is None:
        _model, _, _preprocess = open_clip.create_model_and_transforms(
            MODEL_NAME, pretrained=PRETRAINED
        )
        _model = _model.to(_device).eval()
        _tokenizer = open_clip.get_tokenizer(MODEL_NAME)
    return _model, _preprocess, _tokenizer


def embed_images(filepaths, batch_size=16):
    """Return an (N, D) float32 numpy array of L2-normalized image embeddings."""
    model, preprocess, _ = get_model()
    all_embeddings = []

    with torch.no_grad():
        for i in range(0, len(filepaths), batch_size):
            batch_paths = filepaths[i : i + batch_size]
            images = torch.stack(
                [preprocess(Image.open(p).convert("RGB")) for p in batch_paths]
            ).to(_device)
            features = model.encode_image(images)
            features = features / features.norm(dim=-1, keepdim=True)
            all_embeddings.append(features.cpu().numpy())

    return np.concatenate(all_embeddings, axis=0).astype("float32")


def embed_text(queries):
    """Return an (N, D) float32 numpy array of L2-normalized text embeddings."""
    model, _, tokenizer = get_model()
    tokens = tokenizer(queries).to(_device)

    with torch.no_grad():
        features = model.encode_text(tokens)
        features = features / features.norm(dim=-1, keepdim=True)

    return features.cpu().numpy().astype("float32")


def cosine_similarity(a, b):
    """Cosine similarity between two L2-normalized vectors (or batches of them)."""
    a = np.atleast_2d(a)
    b = np.atleast_2d(b)
    return a @ b.T


class VectorIndex:
    """A small FAISS-backed vector index with metadata filtering."""

    def __init__(self, embeddings, metadata):
        import faiss

        self.metadata = metadata  # list of dicts, same order as embeddings
        self.dim = embeddings.shape[1]
        self.index = faiss.IndexFlatIP(self.dim)  # inner product == cosine, since vectors are normalized
        self.index.add(embeddings)

    def search(self, query_embedding, top_k=5, category=None):
        """Search the index, optionally filtering results to a single category."""
        query_embedding = np.atleast_2d(query_embedding).astype("float32")

        if category is None:
            scores, indices = self.index.search(query_embedding, top_k)
            return self._format_results(scores[0], indices[0])

        # Metadata filter: over-fetch then filter down to top_k matching rows.
        fetch_k = min(len(self.metadata), max(top_k * 10, 50))
        scores, indices = self.index.search(query_embedding, fetch_k)

        filtered = [
            (score, idx)
            for score, idx in zip(scores[0], indices[0])
            if self.metadata[idx]["category"] == category
        ]
        filtered = filtered[:top_k]
        return self._format_results(
            [s for s, _ in filtered], [i for _, i in filtered]
        )

    def _format_results(self, scores, indices):
        results = []
        for score, idx in zip(scores, indices):
            if idx == -1:
                continue
            row = dict(self.metadata[idx])
            row["score"] = float(score)
            results.append(row)
        return results
