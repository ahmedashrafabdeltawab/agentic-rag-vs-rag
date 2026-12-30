"""Exact dense search with bge-m3 embeddings served by Ollama."""

import hashlib
import time

import httpx
import numpy as np

from .data import DATA_DIR, Passage
from .llm import OLLAMA_URL

EMBEDDER = "bge-m3"


class DenseRetriever:
    def __init__(self, passages: list[Passage]):
        self.client = httpx.Client(base_url=OLLAMA_URL, timeout=600)
        self.seconds = 0.0  # total time spent searching
        self._queries: dict[str, np.ndarray] = {}
        texts = [f"{p.title}. {p.text}" for p in passages]
        digest = hashlib.sha256("\x00".join([EMBEDDER, *texts]).encode()).hexdigest()[:16]
        cache = DATA_DIR / f"embeddings-{digest}.npy"
        if cache.exists():
            self.matrix = np.load(cache)
        else:
            parts = []
            for start in range(0, len(texts), 64):
                parts.append(self._encode(texts[start : start + 64]))
                if start % 3200 == 0:
                    print(f"embedded {start}/{len(texts)}", flush=True)
            self.matrix = np.concatenate(parts)
            np.save(cache, self.matrix)
            self.client.post("/api/generate", json={"model": EMBEDDER, "keep_alive": 0})

    def _encode(self, texts: list[str], on_cpu: bool = False) -> np.ndarray:
        body = {"model": EMBEDDER, "input": texts, "keep_alive": "30m"}
        if on_cpu:
            body["options"] = {"num_gpu": 0}
        response = self.client.post("/api/embed", json=body)
        response.raise_for_status()
        vectors = np.asarray(response.json()["embeddings"], dtype=np.float32)
        return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)

    def search(self, query: str, k: int) -> list[int]:
        start = time.perf_counter()
        if query not in self._queries:
            # On the CPU: a 4 GB GPU cannot hold this model and the LLM together, and
            # swapping them at every agent step costs far more than one short embedding.
            self._queries[query] = self._encode([query], on_cpu=True)[0]
        scores = self.matrix @ self._queries[query]
        top = np.argpartition(-scores, k)[:k]
        result = top[np.argsort(-scores[top])].tolist()
        self.seconds += time.perf_counter() - start
        return result
