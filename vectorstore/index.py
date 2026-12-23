"""Tạo vector cho output/chunks/*.jsonl và lưu vào Qdrant: python -m vectorstore.index

Chạy lại chỉ tạo vector cho chunk mới hoặc đã đổi nội dung.
"""
import argparse
import json
import logging
import sys
from pathlib import Path

from embedding import ConfigError, EmbeddingError, create_embedder, load_settings
from embedding.config import ENV_FILE

from .store import ChunkStore, StoreError, load_qdrant_settings, open_client

CHUNK_DIR = ENV_FILE.parent / "output" / "chunks"
STEP = 64  # lưu sau mỗi bước, để bị ngắt giữa chừng thì chạy tiếp được


def load_chunks(folder):
    chunks = [json.loads(line) for f in sorted(folder.glob("*.jsonl"))
              for line in f.read_text(encoding="utf-8").splitlines()]
    if not chunks:
        raise StoreError(f"không có chunk nào trong {folder}, hãy chạy python -m chunking.cli trước")
    return chunks


def sync(store, embedder, chunks, prune=False, log=print):
    vectors = store.load_vectors(chunks)
    leaves = [c for c in chunks if c["is_leaf"]]
    todo = [c for c in leaves if c["chunk_id"] not in vectors]
    log(f"Chunk lá: {len(leaves)}, đã có vector {len(leaves) - len(todo)}, cần tạo {len(todo)}")
    for i in range(0, len(todo), STEP):
        part = todo[i:i + STEP]
        new = embedder.embed_documents([c["embed_text"] for c in part])
        store.prepare(new.shape[1])
        vectors.update({c["chunk_id"]: v for c, v in zip(part, new)})
        store.upsert(part, vectors)
        log(f"  đã tạo {i + len(part)}/{len(todo)}")
    # Ghi lại toàn bộ để metadata, liên kết và chunk cha luôn khớp với file mới nhất.
    store.upsert(chunks, vectors)

    current = {}
    for c in chunks:
        current.setdefault(c["file_metadata"]["document_id"], set()).add(c["chunk_id"])
    stored = store.stored_ids()
    stale = [i for doc, ids in current.items() for i in stored.get(doc, set()) - ids]
    orphans = sorted(set(stored) - set(current))
    if prune:
        stale += [i for doc in orphans for i in stored[doc]]
    elif orphans:
        log(f"CẢNH BÁO: Qdrant còn tài liệu không có file chunk: {', '.join(orphans)}. "
            "Thêm --prune để xóa.")
    store.delete(stale)
    if stale:
        log(f"Đã xóa {len(stale)} chunk cũ")
    return len(todo), len(stale)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Tạo vector và lưu chunk vào Qdrant")
    parser.add_argument("--chunks", type=Path, default=CHUNK_DIR)
    parser.add_argument("--dry-run", action="store_true", help="chỉ đếm, không gọi model và không ghi")
    parser.add_argument("--prune", action="store_true", help="xóa tài liệu không còn file chunk")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    client = embedder = None
    try:
        settings, qdrant = load_settings(), load_qdrant_settings()
        chunks = load_chunks(args.chunks)
        client = open_client(qdrant)
        store = ChunkStore(client, qdrant.collection, settings)
        print(f"Embedding:  {settings.mode}, {settings.model}\n"
              f"Qdrant:     {qdrant.url or qdrant.path}\nCollection: {store.collection}")
        if args.dry_run:
            have = store.load_vectors(chunks)
            todo = [c for c in chunks if c["is_leaf"] and c["chunk_id"] not in have]
            words = sum(len(c["embed_text"].split()) for c in todo)
            where = f"gửi tới {settings.api_base_url}" if settings.mode == "api" else "chạy trên máy"
            print(f"Sẽ tạo vector cho {len(todo)} chunk, khoảng {words} từ, {where}. Chưa ghi gì.")
            return 0
        embedder = create_embedder(settings)
        sync(store, embedder, chunks, args.prune)
        print(f"Xong: Qdrant có {client.count(store.collection).count} chunk.")
        return 0
    except (ConfigError, EmbeddingError, StoreError, OSError) as exc:
        print(f"LỖI: {exc}", file=sys.stderr)
        return 1
    finally:
        if embedder:
            embedder.close()
        if client:
            client.close()


if __name__ == "__main__":
    sys.exit(main())
