"""Frozen merchant-description encoder shared by training and inference."""

from functools import lru_cache

import torch
from sentence_transformers import SentenceTransformer

MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
MODEL_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"


@lru_cache(maxsize=1)
def encoder():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return SentenceTransformer(MODEL_ID, revision=MODEL_REVISION, device=device)
