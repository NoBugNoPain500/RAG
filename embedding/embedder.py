"""Hai cách tạo vector, cùng một giao diện: model trên máy (cpu/cuda) và API.

    embedder = create_embedder()
    vectors = embedder.embed_documents([chunk["embed_text"], ...])
    query = embedder.embed_query("Nghỉ thai sản bao lâu?")

Vector trả về đã chuẩn hóa độ dài 1, nên tích vô hướng chính là độ tương đồng cosine.
"""
import logging

import numpy as np

from api_client import ApiError, JsonApi

from .config import ConfigError, load_settings

log = logging.getLogger(__name__)


class EmbeddingError(ApiError):
    """Không tạo được vector."""


def create_embedder(settings=None):
    settings = settings or load_settings()
    return ApiEmbedder(settings) if settings.mode == "api" else LocalEmbedder(settings)


class _Embedder:
    max_tokens = None  # None: không biết giới hạn của model

    def __init__(self, settings):
        self.settings = settings

    def embed_documents(self, texts):
        return self._embed([self.settings.document_prefix + t for t in texts])

    def embed_query(self, text):
        return self._embed([self.settings.query_prefix + text])[0]

    def _embed(self, texts):
        if not texts:
            return np.empty((0, 0), dtype=np.float32)
        return self._encode(texts)

    def close(self):
        pass


class LocalEmbedder(_Embedder):
    def __init__(self, settings):
        super().__init__(settings)
        # Chỉ nạp torch khi cần, để chế độ api không phải cài.
        try:
            import torch
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise ConfigError(f"EMBEDDING_MODE={settings.mode} cần gói sentence-transformers: {exc}") from exc
        if settings.mode == "cuda" and not torch.cuda.is_available():
            reason = ("PyTorch đang cài là bản chỉ hỗ trợ CPU" if torch.version.cuda is None
                      else "không thấy GPU, kiểm tra driver NVIDIA")
            raise ConfigError(f"EMBEDDING_MODE=cuda nhưng không dùng được CUDA: {reason}. "
                              "Sửa lỗi này hoặc đặt EMBEDDING_MODE=cpu")
        self.model = SentenceTransformer(settings.model, device=settings.mode)
        self.max_tokens = self.model.max_seq_length

    def count_document_tokens(self, texts):
        texts = [self.settings.document_prefix + t for t in texts]
        return self._count(texts)

    def _count(self, texts):
        return [len(ids) for ids in self.model.tokenizer(texts, truncation=False, verbose=False)["input_ids"]]

    def _encode(self, texts):
        if self.max_tokens:
            over = sum(n > self.max_tokens for n in self._count(texts))
            if over:
                log.warning("%d/%d đoạn vượt %d token, model sẽ bỏ phần cuối",
                            over, len(texts), self.max_tokens)
        return self.model.encode(texts, batch_size=self.settings.batch_size,
                                 normalize_embeddings=True, convert_to_numpy=True,
                                 show_progress_bar=False).astype(np.float32)


class ApiEmbedder(_Embedder):
    def __init__(self, settings, transport=None, **options):
        super().__init__(settings)
        self.api = JsonApi(settings.api_base_url, settings.api_key, settings.api_timeout,
                           transport, **options)

    def close(self):
        self.api.close()

    def _encode(self, texts):
        size = self.settings.batch_size
        rows = [row for i in range(0, len(texts), size) for row in self._request(texts[i:i + size])]
        try:
            vectors = np.asarray(rows, dtype=np.float32)
        except (TypeError, ValueError) as exc:
            raise EmbeddingError("API trả về vector không hợp lệ hoặc khác số chiều") from exc
        norms = np.linalg.norm(vectors, axis=1, keepdims=True) if vectors.ndim == 2 else np.zeros(1)
        if not (np.isfinite(norms).all() and (norms > 0).all()):
            raise EmbeddingError("API trả về vector rỗng hoặc không hợp lệ")
        return vectors / norms

    def _request(self, texts):
        payload = {"model": self.settings.model, "input": texts, "encoding_format": "float"}
        if self.settings.api_dimensions:
            payload["dimensions"] = self.settings.api_dimensions
        try:
            return self._parse(self.api.post("embeddings", payload), len(texts))
        except ApiError as exc:
            raise EmbeddingError(str(exc), exc.fatal) from exc

    @staticmethod
    def _parse(body, expected):
        try:
            data = sorted(body["data"], key=lambda d: d["index"])
            vectors = [d["embedding"] for d in data]
            indexes = [d["index"] for d in data]
        except (KeyError, TypeError, ValueError) as exc:
            raise EmbeddingError("API trả về dữ liệu không đúng dạng OpenAI /embeddings") from exc
        if indexes != list(range(expected)):
            raise EmbeddingError(f"API trả về {len(vectors)} vector cho {expected} đoạn văn bản")
        return vectors
