"""A deterministic, dependency-free embedder: signed feature hashing.

Every token (and optionally every adjacent token pair) is hashed into one of
``dim`` buckets and added with a sign of ``+1`` or ``-1``; the resulting count
vector is L2-normalised.  This is the *feature hashing* of Weinberger, Dasgupta,
Langford, Smola & Attenberg, "Feature Hashing for Large Scale Multitask
Learning" (NIPS 2009): the signed sum makes the expected dot product of two
hashed vectors equal to the dot product of their true feature vectors, so the
random collision noise averages out instead of biasing the similarity.

Why this and not a real model: it needs no download, no network and no extra
dependency, so the core package and CI run anywhere and give bit-identical
vectors on every platform.  It is a *lexical* embedding, not a semantic one:
it captures term overlap (plus word order through bigrams), which is exactly
what a from-scratch baseline should be compared against.  Swap in a real model
with ``retrieval_lab.extras.SentenceTransformerEmbedder`` to see what semantics
buy.

The hash is ``zlib.crc32`` rather than Python's built-in ``hash`` because the
latter is salted per process (PYTHONHASHSEED) and would make vectors
irreproducible.  ``crc32`` is specified exactly and is stable across platforms,
Python versions and runs.
"""

from __future__ import annotations

import zlib
from collections.abc import Sequence
from itertools import pairwise

import numpy as np

from retrieval_lab.dense.base import l2_normalize
from retrieval_lab.tokenizer import tokenize

__all__ = ["HashingEmbedder"]


class HashingEmbedder:
    """Signed feature hashing over unigrams and bigrams.

    Parameters
    ----------
    dim:
        Number of buckets (the vector width).
    seed:
        Seed of the CRC32 hash; change it to get an independent embedding.
    use_bigrams:
        Add ``token_i + "_" + token_{i+1}`` features (default ``True``).
    """

    name = "hashing"

    def __init__(self, dim: int = 384, *, seed: int = 0, use_bigrams: bool = True) -> None:
        if dim <= 0:
            raise ValueError("dim must be positive")
        self._dim = int(dim)
        self._seed = int(seed) & 0xFFFFFFFF
        self._use_bigrams = bool(use_bigrams)

    @property
    def dim(self) -> int:
        """Width of the produced vectors."""
        return self._dim

    def _features(self, text: str) -> list[str]:
        tokens = tokenize(text)
        if not self._use_bigrams:
            return tokens
        bigrams = [f"{first}_{second}" for first, second in pairwise(tokens)]
        return tokens + bigrams

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        """Embed ``texts`` into a ``(len(texts), dim)`` float32 matrix."""
        out = np.zeros((len(texts), self._dim), dtype=np.float32)
        seed = self._seed
        dim = self._dim
        for row, text in enumerate(texts):
            features = self._features(text)
            if not features:
                continue
            hashes = np.fromiter(
                (zlib.crc32(feature.encode("utf-8"), seed) for feature in features),
                dtype=np.uint32,
                count=len(features),
            )
            buckets = (hashes % np.uint32(dim)).astype(np.int64)
            # The top bit is ~independent of the low bits of a CRC32, which is
            # what the bucket uses, so sign and bucket do not correlate.
            signs = np.where((hashes >> np.uint32(31)) == 1, -1.0, 1.0)
            out[row] = np.bincount(buckets, weights=signs, minlength=dim).astype(np.float32)
        return l2_normalize(out)
