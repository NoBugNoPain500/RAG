"""Kiểm tra cấu hình embedding trong env: python -m embedding.cli

Chế độ api chỉ gửi vài câu thử, không gửi nội dung tài liệu.
"""
import json
import logging
import sys
import time

from .config import ENV_FILE, ConfigError, load_settings
from .embedder import EmbeddingError, create_embedder

CHUNK_DIR = ENV_FILE.parent / "output" / "chunks"
QUESTION = "Người lao động được nghỉ phép năm bao nhiêu ngày?"
RELATED = "Mỗi năm người lao động được nghỉ 12 ngày phép hưởng nguyên lương."
UNRELATED = "Máy tính phải được cài đặt phần mềm diệt virus."


def main():
    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    for name in ("httpx", "sentence_transformers", "transformers", "huggingface_hub"):
        logging.getLogger(name).setLevel(logging.ERROR)
    try:
        settings = load_settings()
        print(f"Chế độ:      {settings.mode}\nModel:       {settings.model}")
        if settings.mode == "api":
            print(f"Địa chỉ API: {settings.api_base_url}\nAPI key:     đã đặt")
        embedder = create_embedder(settings)
        start = time.perf_counter()
        query = embedder.embed_query(QUESTION)
        related, unrelated = embedder.embed_documents([RELATED, UNRELATED]) @ query
        print(f"Số chiều:    {len(query)}\nThời gian:   {time.perf_counter() - start:.2f} giây cho 3 câu thử")
        print(f"Độ giống:    câu liên quan {related:.3f}, câu không liên quan {unrelated:.3f}")
        if settings.mode != "api":
            report_tokens(embedder)
        embedder.close()
    except (ConfigError, EmbeddingError, OSError) as exc:
        print(f"LỖI: {exc}", file=sys.stderr)
        return 1
    print("Cấu hình dùng được.")
    return 0


def report_tokens(embedder):
    leaves = [c for f in sorted(CHUNK_DIR.glob("*.jsonl"))
              for c in map(json.loads, f.read_text(encoding="utf-8").splitlines()) if c["is_leaf"]]
    if not leaves or not embedder.max_tokens:
        return
    counts = embedder.count_document_tokens([c["embed_text"] for c in leaves])
    over = sorted(((n, c["chunk_id"]) for n, c in zip(counts, leaves) if n > embedder.max_tokens),
                  reverse=True)
    print(f"Độ dài chunk: dài nhất {max(counts)} token, giới hạn của model {embedder.max_tokens}")
    if over:
        print(f"CẢNH BÁO: {len(over)}/{len(leaves)} chunk sẽ bị cắt phần cuối, dài nhất:")
        for n, chunk_id in over[:5]:
            print(f"  {n} token  {chunk_id}")


if __name__ == "__main__":
    sys.exit(main())
