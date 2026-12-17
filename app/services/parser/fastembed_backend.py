"""FastEmbed backend for isolated parent-child retrieval."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Sequence

FASTEMBED_HF_MODEL = "intfloat/multilingual-e5-small"
FASTEMBED_MODEL_FILE = "onnx/model_O4.onnx"
FASTEMBED_DIMENSION = 384
PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_FASTEMBED_CACHE = PROJECT_ROOT / ".cache" / "fastembed"


class FastEmbedEmbeddingBackend:
    """FastEmbed ONNX backend for multilingual-e5-small passage retrieval."""

    dimension = FASTEMBED_DIMENSION

    def __init__(self, model_file: str = FASTEMBED_MODEL_FILE) -> None:
        try:
            from fastembed import TextEmbedding
            from fastembed.common.model_description import ModelSource, PoolingType
        except ImportError as exc:
            raise RuntimeError(
                "FastEmbed backend requires `fastembed`; install requirements.txt first"
            ) from exc

        model_key = f"{FASTEMBED_HF_MODEL}-isolated-{Path(model_file).stem}"
        TextEmbedding.add_custom_model(
            model=model_key,
            pooling=PoolingType.MEAN,
            normalization=True,
            sources=ModelSource(hf=FASTEMBED_HF_MODEL),
            dim=FASTEMBED_DIMENSION,
            model_file=model_file,
        )
        self.model_id = f"fastembed:{FASTEMBED_HF_MODEL}:{model_file}"
        cache_dir = os.environ.get("FASTEMBED_CACHE_PATH") or str(DEFAULT_FASTEMBED_CACHE)
        self._model = TextEmbedding(model_name=model_key, cache_dir=cache_dir)

    @staticmethod
    def _passage(text: str) -> str:
        return f"passage: {text}"

    @staticmethod
    def _query(text: str) -> str:
        return f"query: {text}"

    def embed_documents(self, texts: Sequence[str]) -> Sequence[Sequence[float]]:
        return list(self._model.embed([self._passage(text) for text in texts]))

    def embed_queries(self, texts: Sequence[str]) -> Sequence[Sequence[float]]:
        return list(self._model.embed([self._query(text) for text in texts]))
