"""Test truy xuất: gộp, hiệu lực, chọn chunk, ghép ngữ cảnh, ColBERT. Không cần mạng hay model."""
import logging
import sys
import unittest
from datetime import date
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from qdrant_client import QdrantClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from api_client import ApiError  # noqa: E402
from chat.understand import Query  # noqa: E402
from embedding.config import ConfigError  # noqa: E402
from retrieval import pipeline  # noqa: E402
from retrieval.context import assemble  # noqa: E402
from retrieval.pipeline import Retriever, rrf  # noqa: E402
from retrieval.rerank import ColbertReranker, LlmReranker, create_reranker, load_rerank_mode  # noqa: E402
from retrieval.validity import Validity  # noqa: E402
from vectorstore.colbert import ColbertStore, sync  # noqa: E402

DAY = date(2026, 12, 24)
DOCS = {"OLD": {"source_type": "legal_doc", "effective_date": "2016-01-01"},
        "NEW": {"source_type": "legal_doc", "effective_date": "2025-07-01", "replaces": "OLD", "status": "active"},
        "SOON": {"source_type": "legal_doc", "effective_date": "2027-01-01", "status": "active"},
        "VDL": {"source_type": "internal_policy", "effective_date": "2026-08-01"}}


def chunk(cid, **kw):
    return {"chunk_id": cid, "document_id": cid.split("__")[0], "citation": f"[{cid}]", "text": cid,
            "embed_text": f"nội dung {cid}", "is_leaf": True, "child_ids": [], **kw}


class FakeChunks:
    """hits: {(câu hỏi, tài liệu hoặc None): [chunk_id]}"""

    def __init__(self, hits, extra=()):
        self.hits, self.calls = hits, []
        self.all = {i: chunk(i) for ids in hits.values() for i in ids} | {c["chunk_id"]: c for c in extra}

    def documents(self):
        return DOCS

    def search(self, text, dense, limit, document_id=None):
        key = document_id if document_id is None or isinstance(document_id, str) else tuple(document_id)
        self.calls.append((text, key))
        return [(1.0, self.all[i]) for i in self.hits.get((text, key), [])[:limit]]

    def get_many(self, ids):
        return {i: self.all[i] for i in ids if i in self.all}


class FakeGraph:
    def __init__(self, **rows):
        self.rows = {getattr(pipeline, k): v for k, v in rows.items()}

    def query(self, cypher, **params):
        return self.rows.get(cypher, [])


class Reverse:
    cheap = True

    def order(self, texts, chunks):
        return chunks[::-1]


def retriever(hits, extra=(), reranker=None, **rows):
    return Retriever(SimpleNamespace(embed_query=lambda t: [0.0]), FakeChunks(hits, extra), FakeGraph(**rows), reranker)


def picked(r, question="q", original="q", **kw):
    return [c["chunk_id"] for c in r.select(Query(original, question, kw.pop("day", DAY), **kw))]


class ValidityTest(unittest.TestCase):
    def test_dates_decide_not_status(self):
        v = Validity(DOCS)
        self.assertIn("ĐÃ HẾT HIỆU LỰC từ 01/07/2025", v.note("OLD", DAY))
        self.assertEqual(v.note("OLD", date(2025, 6, 30)), "")
        self.assertIn("CHƯA CÓ HIỆU LỰC", v.note("SOON", DAY))
        self.assertEqual(v.note("SOON", date(2027, 1, 1)), "")
        self.assertEqual((v.note("VDL", DAY), v.note("không biết", DAY)), ("", ""))
        self.assertEqual(v.successor, {"OLD": "NEW"})


class SelectTest(unittest.TestCase):
    def test_rrf_rewards_agreement(self):
        self.assertEqual(rrf([["a", "b"], ["b", "c"]])[0], "b")

    def test_both_wordings_are_searched(self):
        r = retriever({("gốc", None): ["VDL__1"], ("viết lại", None): ["NEW__1"]})
        self.assertEqual(set(picked(r, "viết lại", "gốc")), {"VDL__1", "NEW__1"})

    def test_top_of_fusion_survives_reranking(self):
        ids = [f"VDL__{i}" for i in range(20)]
        got = picked(retriever({("q", None): ids}, reranker=Reverse()))
        self.assertEqual(len(got), pipeline.KEEP)
        self.assertTrue({"VDL__0", "VDL__1", "VDL__19"} <= set(got))

    def test_old_law_is_kept_behind_and_replacement_is_searched(self):
        r = retriever({("q", None): [f"OLD__{i}" for i in range(20)], ("q", "NEW"): ["NEW__9"]})
        got = picked(r)
        self.assertEqual(got[0], "NEW__9")
        self.assertEqual(len(got), 1 + pipeline.MAX_INVALID)
        self.assertEqual(len(picked(r, day=date(2024, 1, 1))), pipeline.KEEP)

    def test_each_sub_question_gets_its_share(self):
        r = retriever({("q", None): [f"VDL__{i}" for i in range(20)], ("luật", ("NEW", "OLD", "SOON")): ["NEW__1", "NEW__2", "NEW__3"],
                       ("nội quy", ("VDL",)): ["VDL__0"]})
        got = picked(r, subs=(("luật", "law"), ("nội quy", "company")))
        self.assertTrue({"NEW__1", "NEW__2"} <= set(got))
        self.assertLessEqual(len(got), pipeline.KEEP)

    def test_scope_prefers_but_does_not_exclude(self):
        r = retriever({("q", None): ["NEW__1"], ("q", ("VDL",)): ["VDL__1"]})
        self.assertEqual(set(picked(r, scope="company")), {"NEW__1", "VDL__1"})

    def test_graph_reference_to_an_article_brings_its_clauses(self):
        parent = chunk("NEW__D5", is_leaf=False, child_ids=["NEW__D5__K1", "NEW__D5__K2"])
        r = retriever({("q", None): ["VDL__1"]}, [parent, chunk("NEW__D5__K1"), chunk("NEW__D5__K2")],
                      RELATED=[{"id": "NEW__D5", "kind": 0, "rank": 0}, {"id": "đã xóa", "kind": 0, "rank": 1}])
        self.assertEqual(picked(r), ["VDL__1", "NEW__D5__K1", "NEW__D5__K2"])

    def test_nothing_found(self):
        self.assertEqual(picked(retriever({})), [])
        self.assertIn("Quy tắc", retriever({})(Query("q", "q", DAY), 5000))


def fact(cid, **kw):
    return {"id": cid, "source": "a", "type": "T", "target": "b", "value": "12 ngày", "condition": "", "description": "",
            "chunk_id": cid, "citation": f"[{cid}]", "document_id": cid.split("__")[0], **kw}


class ContextTest(unittest.TestCase):
    def test_conflicting_facts_first_and_expired_sources_ignored(self):
        other = {"fact": "VDL__2", "value": "14 ngày", "condition": "", "citation": "x", "document_id": "NEW"}
        r = retriever({}, FACTS=[fact("VDL__1"), fact("VDL__2")],
                      OTHER_VALUES=[other, {**other, "value": "9 ngày", "document_id": "OLD"}])
        facts = r.facts([chunk("VDL__1"), chunk("VDL__2")], DAY)
        self.assertEqual([f["id"] for f in facts], ["VDL__2", "VDL__1"])
        self.assertEqual([o["value"] for o in facts[0]["others"]], ["14 ngày"])

    def build(self, budget, chunks=None, communities=()):
        chunks = chunks or [chunk(f"VDL__{i}", embed_text=f"<{i}>" + "x" * 900 + f"</{i}>") for i in range(20)]
        missing = [{"label": "Điều 9", "name": "", "document": "1/2020", "reason": "chưa nạp"}]
        return assemble(chunks, [fact(c["chunk_id"], others=[]) for c in chunks], missing, communities,
                        lambda d: "ĐÃ HẾT HIỆU LỰC" if d == "OLD" else "", DAY, budget)

    def test_budget_keeps_warnings_and_whole_chunks(self):
        for budget in (3000, 12000, 20000):
            text = self.build(budget)
            self.assertLessEqual(len(text), budget)
            self.assertIn("Điều 9", text)
            self.assertIn("## Quan hệ", text)
            self.assertIn("<0>", text)
            for i in range(20):
                self.assertEqual(f"<{i}>" in text, f"</{i}>" in text)

    def test_status_label_and_community(self):
        text = self.build(9000, [chunk("OLD__1")], [{"title": "Chủ đề", "summary": "s", "findings": ["f"]}])
        self.assertIn("[OLD__1] (ĐÃ HẾT HIỆU LỰC)", text)
        self.assertLess(text.index("Chủ đề"), text.index("## Điều khoản"))


class FakeEncoder:
    def __init__(self):
        self.seen = []

    def encode(self, texts):
        self.seen += texts
        return [np.eye(4)[[ord(ch) % 4 for ch in t]] for t in texts]

    def encode_query(self, texts):
        return np.concatenate([v / len(v) for v in self.encode(texts)])


class RerankTest(unittest.TestCase):
    def setUp(self):
        logging.disable(logging.WARNING)
        self.addCleanup(logging.disable, logging.NOTSET)

    def test_colbert_index_and_scores(self):
        client, encoder = QdrantClient(":memory:"), FakeEncoder()
        self.addCleanup(client.close)
        store = ColbertStore(client, "t", "x/m")
        items = [chunk("VDL__a", embed_text="dd"), chunk("VDL__b", embed_text="ab"), chunk("VDL__p", is_leaf=False)]
        self.assertEqual(sync(store, encoder, items, log=lambda _: None), (2, 0))
        encoder.seen.clear()
        self.assertEqual(sync(store, encoder, items, log=lambda _: None), (0, 0))
        self.assertEqual(encoder.seen, [])
        self.assertAlmostEqual(store.scores(encoder.encode_query(["ab"]), ["VDL__a", "VDL__b"])["VDL__b"], 1, 3)
        new = chunk("VDL__new", embed_text="b")
        ranker = ColbertReranker(store, encoder)
        self.assertEqual([c["chunk_id"] for c in ranker.order(["ab"], items[:2])], ["VDL__b", "VDL__a"])
        self.assertEqual(ranker.order(["ab"], [new, *items[:2]]), [new, *items[:2]])  # index dở: giữ nguyên
        items[1]["embed_text"] = "cd"
        self.assertEqual(sync(store, encoder, items[1:], log=lambda _: None), (1, 1))
        self.assertEqual(set(store.stored()), {"VDL__b"})

    def llm(self, reply):
        def complete_json(system, user, schema, quick=False):
            if isinstance(reply, Exception):
                raise reply
            return {"ids": reply}
        return LlmReranker(SimpleNamespace(complete_json=complete_json))

    def test_llm_can_only_reorder(self):
        items = [chunk(f"VDL__{i}") for i in range(4)]
        for reply, expected in (([3, 3, 99, 0, "2", True, 1], "2013"), ([], "0123"), ("x", "0123"), (ApiError("429"), "0123")):
            got = self.llm(reply).order(["q"], items)
            self.assertEqual("".join(c["chunk_id"][-1] for c in got), expected)
        with self.assertRaises(ApiError):
            self.llm(ApiError("sai key", fatal=True)).order(["q"], items)

    def test_mode_and_missing_index(self):
        self.assertEqual(load_rerank_mode(env_file=None, environ={}), "colbert")
        with self.assertRaises(ConfigError):
            load_rerank_mode(env_file=None, environ={"RERANK": "gpu"})
        client = QdrantClient(":memory:")
        self.addCleanup(client.close)
        self.assertIsNone(create_reranker("colbert", client, "t"))
        self.assertIsNone(create_reranker("off", client, "t"))


if __name__ == "__main__":
    unittest.main()
