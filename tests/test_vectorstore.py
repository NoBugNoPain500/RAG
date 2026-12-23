"""Chạy từ thư mục gốc dự án: python -m unittest discover tests"""
import os
import sys
import unittest
from pathlib import Path

import numpy as np
from qdrant_client import QdrantClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from chunking.cli import chunk_text  # noqa: E402
from embedding.config import load_settings  # noqa: E402
from vectorstore.index import sync  # noqa: E402
from vectorstore.sparse import document_vector, query_vector, tokenize  # noqa: E402
from vectorstore.store import ChunkStore, StoreError  # noqa: E402

A = """### Điều 1. Nghỉ phép
1. Người lao động được nghỉ mười hai ngày phép mỗi năm.
2. Nghỉ thai sản sáu tháng.
### Điều 2. Công tác
Phụ cấp công tác 250,000 đồng mỗi ngày.
"""


def chunks(body, doc_id="A", max_words=12):
    return chunk_text(f"---\ndocument_id: {doc_id}\ntitle: T\n---\n{body}", "a.md", max_words)[1]


class FakeEmbedder:
    def __init__(self, size=8):
        self.size, self.seen = size, []

    def embed_documents(self, texts):
        self.seen += texts
        return np.array([self.embed_query(t) for t in texts])

    def embed_query(self, text):
        v = np.random.default_rng(sum(text.encode())).normal(size=self.size)
        return v / np.linalg.norm(v)


class Sparse(unittest.TestCase):
    def test_tokens(self):
        self.assertEqual(tokenize("Thai sản: 250,000"), ["thai", "sản", "250.000", "thai sản", "sản 250.000"])
        self.assertEqual(tokenize("250.000"), tokenize("250,000"))

    def test_query_overlaps_document(self):
        doc = document_vector("Nghỉ thai sản sáu tháng")
        self.assertEqual(len(query_vector("thai sản").keys() & doc.keys()), 3)


class Store(unittest.TestCase):
    """Đặt QDRANT_TEST_URL để chạy cùng bộ test này trên server thật."""

    def setUp(self):
        url = os.environ.get("QDRANT_TEST_URL")
        self.client = QdrantClient(url=url) if url else QdrantClient(":memory:")
        self.store = self.make("test_vectorstore")
        self.client.delete_collection(self.store.collection)
        self.addCleanup(self.client.close)
        self.addCleanup(lambda: self.client.delete_collection(self.store.collection))
        self.embedder = FakeEmbedder()

    def make(self, name, **env):
        return ChunkStore(self.client, name, load_settings(None, env))

    def sync(self, items, **kw):
        self.embedder.seen.clear()
        self.log = []
        return sync(self.store, self.embedder, items, log=self.log.append, **kw)

    def test_leaves_searchable_and_parent_only_retrievable(self):
        items = chunks(A)
        self.sync(items)
        self.assertEqual(self.client.count(self.store.collection).count, len(items))
        parent = next(c for c in items if not c["is_leaf"])
        for mode in ("hybrid", "dense", "sparse"):
            hits = self.store.search("nghỉ thai sản", self.embedder.embed_query("x"), 20, mode=mode)
            self.assertTrue(hits and all(c["is_leaf"] for _, c in hits), mode)
        self.assertEqual(self.store.get(parent["chunk_id"])["text"], parent["text"])
        self.assertIsNone(self.store.get("khong-co"))

    def test_keyword_search_finds_exact_terms(self):
        self.sync(chunks(A))
        for question, expected in (("thai sản", "A__D1__K2"), ("250.000 đồng", "A__D2")):
            hits = self.store.search(question, [0.1] * 8, mode="sparse")
            self.assertEqual(hits[0][1]["chunk_id"], expected)

    def test_rerun_embeds_only_changes_and_keeps_vectors(self):
        self.assertEqual(self.sync(chunks(A)), (3, 0))
        self.assertEqual(self.sync(chunks(A)), (0, 0))
        self.assertEqual(self.embedder.seen, [])
        self.assertEqual(self.sync(chunks(A.replace("sáu tháng", "bảy tháng"))), (1, 0))
        self.assertIn("bảy tháng", self.embedder.seen[0])
        self.assertIn("bảy tháng", self.store.get("A__D1__K2")["text"])

    def test_removed_chunks_are_deleted_but_other_documents_kept(self):
        self.sync(chunks(A) + chunks(A, "B"))
        _, deleted = self.sync(chunks(A.split("### Điều 2")[0]))
        self.assertEqual(deleted, 1)
        self.assertIsNone(self.store.get("A__D2"))
        self.assertIsNotNone(self.store.get("B__D2"))
        self.assertIn("B", self.log[-2])
        self.sync(chunks(A), prune=True)
        self.assertIsNone(self.store.get("B__D2"))

    def test_leaf_that_becomes_parent_leaves_search_results(self):
        self.sync(chunks(A, max_words=100))
        self.sync(chunks(A))
        ids = [c["chunk_id"] for _, c in self.store.search("nghỉ phép", [0.1] * 8, 20)]
        self.assertNotIn("A__D1", ids)
        self.assertIn("A__D1__K1", ids)

    def test_document_filter(self):
        self.sync(chunks(A) + chunks(A, "B"))
        for mode in ("hybrid", "dense", "sparse"):
            hits = self.store.search("nghỉ phép", [0.1] * 8, 20, "B", mode)
            self.assertEqual({c["document_id"] for _, c in hits}, {"B"})

    def test_collection_per_model_and_dimension_guard(self):
        other = self.make("test_vectorstore", EMBEDDING_LOCAL_MODEL="x/other")
        self.assertNotEqual(other.collection, self.store.collection)
        self.sync(chunks(A))
        with self.assertRaisesRegex(StoreError, "8 chiều"):
            self.store.prepare(16)

    def test_interrupted_run_resumes(self):
        items = [c for i in range(40) for c in chunks(A, f"D{i}")]
        real, calls = self.embedder.embed_documents, []

        def flaky(texts):
            calls.append(len(texts))
            if len(calls) == 2:
                raise RuntimeError("mất mạng")
            return real(texts)

        self.embedder.embed_documents = flaky
        with self.assertRaises(RuntimeError):
            self.sync(items)
        self.embedder.embed_documents = real
        self.assertEqual(self.sync(items)[0], 120 - 64)


if __name__ == "__main__":
    unittest.main()
