"""Vector kiểu ColBERT bằng BAAI/bge-m3: mỗi token một vector, dùng để rerank.

Điều khoản được mã hóa sẵn lúc index; khi hỏi chỉ mã hóa câu hỏi nên chạy được trên CPU.
"""
import re

import numpy as np

from .config import ENV_FILE, ConfigError, env_reader

MAX_TOKENS = 1024


def load_colbert_model(env_file=ENV_FILE, environ=None):
    return env_reader(env_file, environ)("COLBERT_MODEL", "BAAI/bge-m3").strip()


class ColbertEncoder:
    def __init__(self, model, device="cpu"):
        try:
            import torch
            from huggingface_hub import hf_hub_download
            from threadpoolctl import threadpool_limits
            from transformers import AutoModel, AutoTokenizer
        except ImportError as exc:
            raise ConfigError(f"rerank bằng ColBERT cần gói sentence-transformers: {exc}") from exc
        # OpenBLAS mặc định mở luồng theo số nhân ảo, tranh nhau với OpenMP của torch và chậm đi nhiều lần.
        self._limit = threadpool_limits(torch.get_num_threads(), user_api="blas")
        self._torch, self.name, self.device = torch, model, device
        try:
            self._tokenizer = AutoTokenizer.from_pretrained(model)
            # Trên CPU float16 chậm hơn float32 rất nhiều.
            kind = torch.float16 if device == "cuda" else torch.float32
            self._model = AutoModel.from_pretrained(model, dtype=kind).to(device).eval()
            head = torch.load(hf_hub_download(model, "colbert_linear.pt"), weights_only=True, map_location=device)
        except Exception as exc:  # thư viện ném nhiều loại lỗi khi thiếu mạng hoặc sai tên
            raise ConfigError(f"không nạp được model rerank {model}: {exc}") from exc
        self._weight, self._bias = head["weight"].float(), head["bias"].float()

    def encode(self, texts):
        """Mỗi đoạn một ma trận (số token, số chiều), từng hàng dài 1."""
        torch = self._torch
        with torch.inference_mode():
            x = self._tokenizer(texts, padding=True, truncation=True, max_length=MAX_TOKENS,
                                return_tensors="pt").to(self.device)
            hidden = self._model(**x).last_hidden_state[:, 1:].float()  # bỏ token đầu câu
            vectors = torch.nn.functional.normalize(hidden @ self._weight.T + self._bias, dim=-1)
            keep = x["attention_mask"][:, 1:].bool()
            return [v[k].cpu().numpy() for v, k in zip(vectors, keep)]

    def encode_query(self, texts):
        """Gộp nhiều cách hỏi thành một truy vấn, mỗi cách hỏi có trọng số như nhau."""
        return np.concatenate([v / len(v) for v in self.encode(list(dict.fromkeys(texts)))])


def collection_suffix(model):
    return "colbert-" + re.sub(r"[^A-Za-z0-9_.-]+", "-", model.rstrip("/").split("/")[-1])
