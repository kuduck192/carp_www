"""Embed every offline state text with the frozen embedding server."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from ..llm.vllm_client import VllmClient
from .corpus import load_corpus

STATE_TASK_TYPE = "SEMANTIC_SIMILARITY"


def embed_texts_parallel(
    client: VllmClient,
    texts: list[str],
    *,
    model: str | None = None,
    chunk_size: int = 256,
    workers: int = 8,
) -> np.ndarray:
    chunks = [texts[start : start + chunk_size] for start in range(0, len(texts), chunk_size)]

    def run(chunk: list[str]) -> list[list[float]]:
        return client.embed_texts(chunk, model, task_type=STATE_TASK_TYPE, timeout_seconds=600.0)

    with ThreadPoolExecutor(max_workers=workers) as executor:
        results = list(executor.map(run, chunks))
    vectors = [vector for chunk in results for vector in chunk]
    return np.asarray(vectors, dtype=np.float32)


def embed_corpus(corpus_path: Path, out_path: Path, *, client: VllmClient, workers: int = 8) -> dict[str, Any]:
    """Writes `<out>.npy` (float16, one row per state in corpus order) and `<out>.json` metadata."""
    dialogues = load_corpus(corpus_path)
    texts = [state["text"] for dialogue in dialogues for state in dialogue["states"]]
    vectors = embed_texts_parallel(client, texts, workers=workers)
    norms = np.linalg.norm(vectors, axis=1)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(out_path.with_suffix(".npy"), vectors.astype(np.float16))
    meta = {
        "corpus": Path(corpus_path).name,
        "dialogues": len(dialogues),
        "states": len(texts),
        "dim": int(vectors.shape[1]) if len(vectors) else 0,
        "task_type": STATE_TASK_TYPE,
        "norm_min": float(norms.min()) if len(norms) else 0.0,
        "norm_max": float(norms.max()) if len(norms) else 0.0,
    }
    out_path.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta
