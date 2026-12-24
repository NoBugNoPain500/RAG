"""Vector ColBERT trong Qdrant: python -m vectorstore.colbert

Nằm ở collection riêng, cùng ID với collection chính. Chỉ dùng để chấm lại các chunk đã tìm được.
"""
import argparse
import hashlib
import logging
import sys
import time
from pathlib import Path

import numpy as np
from qdrant_client import models

from embedding import ConfigError, load_settings
from embedding.colbert import ColbertEncoder, collection_suffix, load_colbert_model

from .index import CHUNK_DIR, load_chunks
from .store import StoreError, load_qdrant_settings, open_client, point_id

STEP = 8     # số chunk mã hóa mỗi lượt, lưu ngay sau mỗi lượt
UPLOAD = 4   # một chunk dài nặng vài MB, Qdrant nhận tối đa 32 MB mỗi lần


class ColbertStore:
    def __init__(self, client, base_name, model):
        self.client, self.model = client, model
        self.collection = f"{base_name}__{collection_suffix(model)}"

    def exists(self):
        return self.client.collection_exists(self.collection)

    def content_hash(self, chunk):
        return hashlib.sha256(f"{self.model}\n{chunk['embed_text']}".encode()).hexdigest()

    def stored(self):
        """{chunk_id: content_hash} đang có."""
        out, offset = {}, None
        while self.exists():
            points, offset = self.client.scroll(self.collection, limit=1000, offset=offset, with_payload=True)
            out.update((p.payload["chunk_id"], p.payload["content_hash"]) for p in points)
            if offset is None:
                break
        return out

    def add(self, chunks, matrices):
        if not self.exists():
            self.client.create_collection(self.collection, vectors_config={"colbert": models.VectorParams(
                size=matrices[0].shape[1], distance=models.Distance.DOT, on_disk=True,
                datatype=models.Datatype.FLOAT16, hnsw_config=models.HnswConfigDiff(m=0),
                multivector_config=models.MultiVectorConfig(comparator=models.MultiVectorComparator.MAX_SIM))})
        points = [models.PointStruct(
            id=point_id(c["chunk_id"]), vector={"colbert": np.round(m.astype(float), 4).tolist()},
            payload={"chunk_id": c["chunk_id"], "content_hash": self.content_hash(c)})
            for c, m in zip(chunks, matrices)]
        for i in range(0, len(points), UPLOAD):
            self.client.upsert(self.collection, points[i:i + UPLOAD], wait=True)

    def delete(self, chunk_ids):
        if chunk_ids:
            self.client.delete(self.collection, models.PointIdsList(points=[point_id(i) for i in chunk_ids]), wait=True)

    def scores(self, query, chunk_ids):
        """{chunk_id: điểm}. Chunk chưa được mã hóa thì không có trong kết quả."""
        if not chunk_ids:
            return {}
        result = self.client.query_points(
            self.collection, query=query.tolist(), using="colbert", limit=len(chunk_ids), with_payload=["chunk_id"],
            query_filter=models.Filter(must=[models.HasIdCondition(has_id=[point_id(i) for i in chunk_ids])]))
        return {p.payload["chunk_id"]: p.score for p in result.points}


def sync(store, encoder, chunks, log=print):
    leaves = {c["chunk_id"]: c for c in chunks if c["is_leaf"]}
    have = store.stored()
    stale = [i for i in have if i not in leaves]
    # Dài ngắn xếp cạnh nhau để không tốn công cho phần đệm.
    todo = sorted((c for i, c in leaves.items() if have.get(i) != store.content_hash(c)),
                  key=lambda c: len(c["embed_text"]))
    log(f"Chunk lá: {len(leaves)}, cần mã hóa {len(todo)}, xóa {len(stale)} chunk cũ")
    total, done, start = sum(len(c["embed_text"]) for c in todo), 0, time.monotonic()
    for i in range(0, len(todo), STEP):
        part = todo[i:i + STEP]
        store.add(part, encoder.encode([c["embed_text"] for c in part]))
        done += sum(len(c["embed_text"]) for c in part)
        if i // STEP % 10 == 0 or i + STEP >= len(todo):
            left = (time.monotonic() - start) * (total - done) / done / 60
            log(f"  {i + len(part)}/{len(todo)}, còn khoảng {left:.0f} phút")
    store.delete(stale)
    return len(todo), len(stale)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Mã hóa sẵn chunk để rerank bằng ColBERT")
    parser.add_argument("--chunks", type=Path, default=CHUNK_DIR,
                        help="thư mục chunk; chunk không có trong đó sẽ bị xóa khỏi collection ColBERT")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    client = None
    try:
        chunks, qdrant, model = load_chunks(args.chunks), load_qdrant_settings(), load_colbert_model()
        client = open_client(qdrant)
        store = ColbertStore(client, qdrant.collection, model)
        print(f"Collection: {store.collection}", flush=True)
        sync(store, ColbertEncoder(model, "cuda" if load_settings().mode == "cuda" else "cpu"), chunks,
             log=lambda s: print(s, flush=True))
        print(f"Xong: {client.count(store.collection).count} chunk có vector ColBERT.")
        return 0
    except (ConfigError, StoreError, OSError) as exc:
        print(f"LỖI: {exc}", file=sys.stderr)
        return 1
    finally:
        if client:
            client.close()


if __name__ == "__main__":
    sys.exit(main())
