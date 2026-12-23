"""Test graph với LLM giả. Đặt NEO4J_TEST_URI, NEO4J_TEST_PASSWORD để chạy cả phần Neo4j
(CẢNH BÁO: phần đó xóa mọi node nhãn KG, chỉ trỏ vào database thử nghiệm)."""
import json
import os
import random
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

import httpx
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from api_client import ApiError  # noqa: E402
from graph import build, community, resolve, search  # noqa: E402
from graph.extract import EXAMPLE_OUTPUT, EXAMPLE_TEXT, Extractor, clean, make_prompt  # noqa: E402
from graph.ontology import Ontology, normalize  # noqa: E402
from graph.references import ReferenceLinker  # noqa: E402
from graph.report import write_report  # noqa: E402
from graph.store import GraphStore, GraphStoreError, Neo4jSettings  # noqa: E402
from embedding import ConfigError  # noqa: E402
from llm import LlmClient, LlmSettings, load_llm_settings  # noqa: E402

ONTOLOGY = Ontology()


def chunk(doc, dieu, khoan="", diem="", text="", numbering="official", so_hieu="", **extra):
    path = [{"type": t, "number": n, "title": ""} for t, n in (("dieu", dieu), ("khoan", khoan), ("diem", diem)) if n]
    cid = f"{doc}__D{dieu}" + (f"__K{khoan}" if khoan else "") + (f"__P_{diem}" if diem else "")
    return {"chunk_id": cid, "level": path[-1]["type"], "is_leaf": True, "parent_id": None, "child_ids": [],
            "prev_id": None, "next_id": None, "ref_path": path, "citation": cid, "numbering": numbering,
            "text": text, "embed_text": text, "word_count": len(text.split()), "file_metadata": {"document_id": doc, "title": doc, "so_hieu": so_hieu},
            **extra}


def answer(entities, relations):
    """entities: {tên: loại}; relations: [(a, loại, b, value, evidence)]"""
    ids = {n: f"e{i}" for i, n in enumerate(entities)}
    return {"entities": [{"id": ids[n], "name": n, "type": t, "description": f"{n}."} for n, t in entities.items()],
            "relations": [{"source": ids.get(a, a), "type": t, "target": ids.get(b, b), "value": v, "condition": "",
                           "description": f"{a} {t} {b} {v}", "evidence": ev} for a, t, b, v, ev in relations]}


class FakeLlm:
    model = "fake"

    def __init__(self, answers=None, same=(), fail=None):
        self.answers, self.same, self.fail, self.calls = answers or {}, {frozenset(p) for p in same}, fail, []

    def complete_json(self, system, user, schema):
        self.calls.append(user)
        if self.fail:
            raise self.fail
        if "results" in schema["required"]:
            rows, lines = [], user.splitlines()[1:-1]
            for i in range(0, len(lines), 2):
                a, b = (normalize(x.split(": ", 1)[1].split(" (")[0]) for x in lines[i:i + 2])
                rows.append({"pair": i // 2 + 1, "same": frozenset((a, b)) in self.same, "reason": ""})
            return {"results": rows}
        if "findings" in schema["required"]:
            return {"title": "Chủ đề", "summary": "Tóm tắt.",
                    "findings": [{"text": "có nguồn", "facts": ["F1"]}, {"text": "bịa", "facts": ["F999"]}]}
        return self.answers[user.split("\n", 1)[1].rsplit("\n", 1)[0]]


class FakeEmbedder:
    """Vector theo từ: tên càng chung nhiều từ càng gần nhau."""
    settings = SimpleNamespace(model="fake-embed", api_dimensions=None, document_prefix="")

    def __init__(self):
        self.count = 0

    def embed_documents(self, texts):
        self.count += len(texts)
        return np.array([self.embed_query(t) for t in texts])

    def embed_query(self, text):
        v = np.full(64, 1e-3)
        for w in normalize(text).split():
            v[sum(ord(c) * (i + 1) for i, c in enumerate(w)) % 64] += 1
        return v / np.linalg.norm(v)


class ReferenceTest(unittest.TestCase):
    def link(self, *chunks):
        return ReferenceLinker(list(chunks), ONTOLOGY).link()

    def targets(self, text, **kw):
        base = [chunk("L", "5", k, text=f"{k}. nội dung") for k in "1234"]
        base += [chunk("L", "6", text="1. một\n  - a) x\n  - b) y\n2. hai"), chunk("L", "7", text="bảy"),
                 chunk("L", "8", "1", "a–c", text="x"), chunk("L", "8", "1", "d–đ", text="y")]
        source = chunk("L", kw.pop("dieu", "9"), kw.pop("khoan", "1"), text=text, **kw)
        base = [c for c in base if c["chunk_id"] != source["chunk_id"]]
        edges, missing, ambiguous = self.link(*base, source)
        self.missing, self.ambiguous = list(missing), ambiguous
        self.precision = {b[3:]: p["precision"] for (_, b), p in edges.items()}
        return sorted(self.precision)

    def test_phrasings(self):
        for text, want in {
            "theo khoản 1 Điều 5 của Luật này": ["D5__K1"],
            "theo các khoản 1, 2 và 4 Điều 5": ["D5__K1", "D5__K2", "D5__K4"],
            "tại Điều 5 khoản 1–3": ["D5__K1", "D5__K2", "D5__K3"],
            "điểm đ khoản 1 Điều 8": ["D8__K1__P_d-đ"],
            "Điều 8 khoản 1 điểm b": ["D8__K1__P_a-c"],
            "các Điều 6–7": ["D6", "D7"],
            "địa điểm a, thời điểm b": [],
            "Điều này cũng áp dụng cho mọi người": [],
            "Khoản này được thanh toán cùng kỳ lương": [],
            "trong 3 khoản tiền": [],
        }.items():
            with self.subTest(text):
                ids = [t.replace("P_d-đ", "P_d–đ") for t in self.targets(text)]
                self.assertEqual(ids, [w.replace("P_d-đ", "P_d–đ").replace("P_a-c", "P_a–c") for w in want])

    def test_relative_to_current_provision(self):
        self.assertEqual(self.targets("theo khoản 2 Điều này", dieu="5", khoan="1"), ["D5__K2"])
        self.assertEqual(self.targets("theo khoản 3", dieu="5", khoan="1"), ["D5__K3"])

    def test_point_inside_unsplit_article(self):
        self.assertEqual(self.targets("điểm b khoản 1 Điều 6"), ["D6"])
        self.assertEqual(self.precision, {"D6": "exact"})
        self.targets("điểm h khoản 1 Điều 6")
        self.assertEqual(self.precision, {"D6": "partial"})

    def test_missing_then_resolved_when_document_arrives(self):
        a = chunk("A", "1", text="theo khoản 2 Điều 9 của Luật số 10/2020/QH14")
        edges, missing, _ = self.link(a)
        self.assertEqual((edges, list(missing)), ({}, ["10/2020/QH14|9|2|"]))
        b = chunk("B", "9", "2", text="2. nội dung", so_hieu="10/2020/QH14")
        for order in ([a, b], [b, a]):
            edges, missing, _ = self.link(*order)
            self.assertEqual((list(edges), missing), ([("A__D1", "B__D9__K2")], {}))

    def test_other_law_is_not_this_law(self):
        self.assertEqual(self.targets("Điều 5, Điều 6 và Điều 7 của Bộ luật Lao động"), [])
        self.assertEqual(len(self.missing), 3)
        self.assertEqual(self.targets("theo Điều 5 của Luật nhà ở"), [])
        self.assertEqual(len(self.ambiguous), 1)

    def test_internal_numbering_never_links_to_official(self):
        self.assertEqual(self.targets("xem Điều 5", numbering="internal"), [])
        self.assertEqual(len(self.ambiguous), 1)
        self.assertEqual(self.targets("khoản 2 Điều này", dieu="5", khoan="7", numbering="internal"), [])


class CleanTest(unittest.TestCase):
    def test_rejects_unsupported_output(self):
        text = "Người lao động được nghỉ phép 12 ngày."
        out = answer({"Người lao động": "ROLE", "nghỉ phép": "BENEFIT", "12 ngày": "CONCEPT", "Điều 5": "CONCEPT",
                      "Bộ Quốc phòng": "ORGANIZATION"},
                     [("Người lao động", "ENTITLED_TO", "nghỉ phép", "12 ngày", "được nghỉ  phép 12 ngày"),
                      ("Người lao động", "ENTITLED_TO", "nghỉ phép", "15 ngày", "được nghỉ phép 15 ngày"),
                      ("Người lao động", "ENTITLED_TO", "e99", "", "được nghỉ phép")])
        entities, relations, dropped = clean(out, chunk("L", "1", text=text), ONTOLOGY)
        self.assertEqual([e["name"] for e in entities], ["Người lao động", "nghỉ phép"])
        self.assertEqual([r["value"] for r in relations], ["12 ngày"])
        self.assertEqual(len(dropped), 5)

    def test_relation_names_and_direction(self):
        self.assertEqual(ONTOLOGY.relation("approved by"), ("APPROVES", True, True))
        self.assertEqual(ONTOLOGY.relation("LIKES"), ("RELATED_TO", False, False))
        text = "Giám đốc duyệt tạm ứng"
        out = answer({"Giám đốc": "ROLE", "tạm ứng": "PROCEDURE"},
                     [("tạm ứng", "APPROVED_BY", "Giám đốc", "", text), ("Giám đốc", "APPROVES", "tạm ứng", "", text)])
        _, relations, _ = clean(out, chunk("L", "1", text=text), ONTOLOGY)
        self.assertEqual({(r["source"], r["type"], r["target"]) for r in relations}, {("Giám đốc", "APPROVES", "tạm ứng")})


class GuardTest(unittest.TestCase):
    def relations(self, text, value="", entities=None):
        out = entities or {"entities": [{"id": "a", "name": "Người lao động", "type": "ROLE", "description": ""},
                                        {"id": "b", "name": "nghỉ phép", "type": "BENEFIT", "description": ""}]}
        out["relations"] = [{"source": "a", "type": "ENTITLED_TO", "target": "b", "value": value, "condition": "",
                             "description": "", "evidence": text}]
        return clean(out, chunk("L", "1", text=text), ONTOLOGY)

    def test_invented_number_is_dropped(self):
        text = "Người lao động được nghỉ phép 12 ngày"
        self.assertEqual(len(self.relations(text, "12 ngày")[1]), 1)
        _, kept, dropped = self.relations(text, "15 ngày")
        self.assertEqual(kept, [])
        self.assertIn("con số", dropped[0]["why"])

    def test_same_number_written_differently_is_kept(self):
        for written, value in (("06 tháng", "6 tháng"), ("250.000 đồng", "250,000 đồng"), ("1,5 lần", "1.5 lần"),
                               ("30 %", "30%"), ("ngày 30 tháng 4", "30/4"), ("5–7 ngày", "5-7 ngày"), ("sáu", "")):
            with self.subTest(value):
                self.assertEqual(len(self.relations(f"Người lao động nghỉ phép {written}", value)[1]), 1)

    def test_one_id_for_two_names_never_picks_the_wrong_one(self):
        es = [{"id": i, "name": n, "type": "CONCEPT", "description": ""}
              for i, n in (("a", "Người lao động"), ("b", "nghỉ phép"), ("a", "Giám đốc"))]
        entities, kept, _ = self.relations("Người lao động nghỉ phép, Giám đốc duyệt", entities={"entities": es})
        self.assertEqual(kept, [])
        self.assertEqual({e["name"] for e in entities}, {"Người lao động", "nghỉ phép", "Giám đốc"})

    def test_garbage_does_not_hang_or_crash(self):
        started = time.time()
        for bad in ("%" * 60 + "a", "% / " * 40 + "a", None, 5):
            clean({"entities": [{"id": 1, "name": bad}, "x", None], "relations": "x"},
                           chunk("L", "1", text="t"), ONTOLOGY)
        clean({"entities": None, "relations": [None, {"source": ["a"]}]}, chunk("L", "1", text="t"), ONTOLOGY)
        self.assertLess(time.time() - started, 2)


class TrialMistakesTest(unittest.TestCase):
    """Các lỗi thấy khi chạy thử qwen3:14b trên 10 chunk thật."""

    def test_prompt_example_passes_our_own_filter(self):
        _, relations, dropped = clean(EXAMPLE_OUTPUT, chunk("L", "1", text=EXAMPLE_TEXT), ONTOLOGY)
        self.assertEqual((len(relations), dropped), (4, []))
        self.assertIn(EXAMPLE_TEXT, make_prompt(ONTOLOGY))
        for r in relations:
            types = {e["name"]: e["type"] for e in EXAMPLE_OUTPUT["entities"]}
            self.assertTrue(ONTOLOGY.fits(r["type"], types[r["source"]], types[r["target"]]), r)

    def test_duty_must_be_an_action(self):
        text = "CBNV phải báo trước cho cấp trên bằng biểu mẫu"
        out = answer({"CBNV": "ROLE", "cấp trên": "ROLE", "biểu mẫu": "ASSET", "báo trước cho cấp trên": "CONDUCT"},
                     [("CBNV", "OBLIGED_TO", b, "", text) for b in ("cấp trên", "biểu mẫu", "báo trước cho cấp trên")])
        _, relations, dropped = clean(out, chunk("L", "1", text=text), ONTOLOGY)
        self.assertEqual([r["target"] for r in relations], ["báo trước cho cấp trên"])
        self.assertEqual(len(dropped), 2)

    def test_reversed_relation_is_still_kept_for_flipping(self):
        text = "người lao động được trợ cấp"
        out = answer({"trợ cấp": "BENEFIT", "người lao động": "ROLE"},
                     [("trợ cấp", "ENTITLED_TO", "người lao động", "", text)])
        self.assertEqual(len(clean(out, chunk("L", "1", text=text), ONTOLOGY)[1]), 1)

    def test_shortened_quote(self):
        text = ("c) Lưu giữ hồ sơ về an toàn lao động; thực hiện báo cáo tai nạn lao động theo quy định")
        def kept(evidence):
            out = answer({"hồ sơ": "ASSET", "báo cáo": "PROCEDURE"}, [("báo cáo", "RELATED_TO", "hồ sơ", "", evidence)])
            return len(clean(out, chunk("L", "1", text=text), ONTOLOGY)[1])
        for good in ("c) ... thực hiện báo cáo tai nạn lao động", "Lưu giữ hồ sơ về… báo cáo tai nạn lao động"):
            self.assertEqual(kept(good), 1, good)
        for bad in ("c) ...", "...", "báo cáo tai nạn lao động ... Lưu giữ hồ sơ về",
                    "Lưu giữ hồ sơ về ... nộp phạt mười triệu đồng", "lưu giữ báo cáo tai nạn"):
            self.assertEqual(kept(bad), 0, bad)


class ResolveTest(unittest.TestCase):
    def test_names(self):
        for a, b in (("NLĐ", "Người lao động"), ("Các CBNV", "người lao động"), ("hoà giải", "Hòa giải"),
                     ("250.000 đồng", "250,000 đồng")):
            self.assertEqual(ONTOLOGY.key(a, "X"), ONTOLOGY.key(b, "X"))
        self.assertEqual(ONTOLOGY.key("Công ty", "VDL_NOIQUY_2026_08"),
                         ONTOLOGY.key("Công ty TNHH Van der Leun Việt Nam", "X"))
        self.assertEqual(ONTOLOGY.key("Công ty", "LAW_ATVSLD_2015"), "công ty")

    def test_guards(self):
        for a, b in (("lao động nam", "lao động nữ"), ("nghỉ 6 tháng", "nghỉ 7 tháng"),
                     ("nghỉ có lương", "nghỉ không có lương"), ("người lao động", "người sử dụng lao động")):
            self.assertIsNotNone(ONTOLOGY.conflict(a, b), (a, b))
        self.assertIsNone(ONTOLOGY.conflict("trợ cấp ốm đau", "tiền ốm đau"))

    def test_no_chaining(self):
        groups = {k: {"names": {k: 1}} for k in "abc"}
        member, refused = resolve.cluster(groups, {("a", "b"): True, ("b", "c"): True, ("a", "c"): False}, ONTOLOGY)
        self.assertEqual(member["a"], {"a", "b"})
        self.assertEqual(member["c"], {"c"})
        self.assertEqual(len(refused), 1)

    def judge(self, llm, count, folder, concurrency=4):
        names = [f"tên {i}" for i in range(count + 1)]
        groups = {k: {"names": {k: 1}, "descriptions": set()} for k in names}
        self.pairs = list(zip(names, names[1:]))
        return resolve.judge(self.pairs, groups, llm, Path(folder) / "d.json", ONTOLOGY, lambda *_: None, concurrency)

    def test_judge_parallel_equals_serial_and_resumes(self):
        same = [("tên 3", "tên 4"), ("tên 70", "tên 71")]
        results = []
        for n in (1, 4):
            with tempfile.TemporaryDirectory() as folder:
                llm = FakeLlm(same=same)
                results.append(self.judge(llm, 110, folder, n))
                self.assertEqual(len(llm.calls), 5)
                self.assertEqual(self.judge(llm, 110, folder, n), results[-1])
                self.assertEqual(len(llm.calls), 5)  # lần hai không hỏi lại
        self.assertEqual(results[0], results[1])
        self.assertEqual({p for p, s in results[0][0].items() if s}, set(same))

    def test_judge_really_runs_in_parallel(self):
        gate = threading.Barrier(4, timeout=10)  # chỉ mở khi có đủ 4 request cùng lúc

        class Llm(FakeLlm):
            def complete_json(self, *args):
                gate.wait()
                return super().complete_json(*args)
        with tempfile.TemporaryDirectory() as folder:
            self.assertEqual(len(self.judge(Llm(), 100, folder)[0]), 100)

    def test_judge_asks_again_for_skipped_pairs(self):
        class Llm(FakeLlm):
            def complete_json(self, *args):
                rows = super().complete_json(*args)["results"]
                return {"results": rows[:20]}  # lô lớn thì bỏ sót
        with tempfile.TemporaryDirectory() as folder:
            decisions, errors = self.judge(Llm(), 50, folder)
        self.assertEqual((len(decisions), errors), (50, []))

    def test_judge_stops_when_server_is_dead(self):
        llm = FakeLlm(fail=ApiError("mất kết nối"))
        with tempfile.TemporaryDirectory() as folder, self.assertRaises(ApiError):
            self.judge(llm, 2500, folder)
        self.assertLess(len(llm.calls), 30)


def corpus():
    rows = [
        ("A", "1", "NLĐ được hưởng trợ cấp thai sản 6 tháng", {"NLĐ": "ROLE", "trợ cấp thai sản": "BENEFIT"},
         [("NLĐ", "ENTITLED_TO", "trợ cấp thai sản", "6 tháng")]),
        ("B", "2", "Người lao động được hưởng chế độ thai sản 7 tháng",
         {"Người lao động": "ROLE", "chế độ thai sản": "BENEFIT"},
         [("chế độ thai sản", "ENTITLED_TO", "Người lao động", "7 tháng")]),
        ("A", "3", "Quấy rối tình dục bị sa thải theo khoản 1 Điều 9 của Luật số 1/2020/QH14",
         {"quấy rối tình dục": "CONDUCT", "sa thải": "SANCTION"}, [("quấy rối tình dục", "PUNISHED_BY", "sa thải", "")]),
        ("B", "4", "Trộm cắp bị sa thải và phải lập biên bản theo Điều 2",
         {"trộm cắp": "CONDUCT", "sa thải": "SANCTION", "lập biên bản": "PROCEDURE"},
         [("trộm cắp", "PUNISHED_BY", "sa thải", ""), ("sa thải", "REQUIRES", "lập biên bản", "")])]
    chunks, answers = [], {}
    for doc, dieu, text, entities, relations in rows:
        chunks.append(chunk(doc, dieu, text=text))
        answers[text] = answer(entities, [(*r, text) for r in relations])
    return chunks, answers


class PipelineTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.work = Path(temp.name)
        self.chunks, answers = corpus()
        self.llm = FakeLlm(answers, same=[("chế độ thai sản", "trợ cấp thai sản")])
        self.embedder = FakeEmbedder()

    def run_all(self, chunks=None, work=None):
        chunks, work = chunks or self.chunks, work or self.work
        extractor = Extractor(work / "extractions", ONTOLOGY, "fake")
        errors = extractor.run(self.llm, chunks, 3, log=lambda *_: None)
        self.vectors = resolve.VectorCache(work / "v.npz", self.embedder, self.embedder.settings)
        return build.assemble(chunks, extractor, self.llm, self.vectors, ONTOLOGY, work, 2, errors.values(),
                              log=lambda *_: None)

    def test_same_graph_whatever_the_order(self):
        first = self.run_all()
        shuffled = self.chunks[:]
        random.Random(1).shuffle(shuffled)
        second = self.run_all(shuffled, self.work / "other")
        for part in ("entities", "facts", "edges", "communities"):
            self.assertEqual(first[part], second[part], part)

    def test_merge_direction_conflict_community(self):
        data = self.run_all()
        names = {e["name"]: e for e in data["entities"].values()}
        self.assertIn("người lao động", names)
        merged = [e for e in names.values() if "thai sản" in e["name"]]
        self.assertEqual(len(merged), 1)
        self.assertEqual(merged[0]["chunk_count"], 2)
        self.assertEqual({f["value"] for f in data["value_conflicts"][0]}, {"6 tháng", "7 tháng"})
        self.assertTrue(any("đảo lại" in n["why"] for n in data["notes"]))
        [c] = data["communities"]
        self.assertEqual(len(c["members"]), 4)
        self.assertEqual(len(c["findings"]), 1)  # ý trích fact không tồn tại bị bỏ
        write_report(self.work / "report.md", data)
        self.assertIn("6 tháng", (self.work / "report.md").read_text(encoding="utf-8"))

    def test_rerun_costs_nothing_and_change_costs_one(self):
        self.run_all()
        calls, vectors = len(self.llm.calls), self.embedder.count
        self.run_all()
        self.assertEqual((len(self.llm.calls), self.embedder.count), (calls, vectors))
        new = "Trộm cắp bị sa thải"
        self.llm.answers[new] = answer({"trộm cắp": "CONDUCT", "sa thải": "SANCTION"},
                                       [("trộm cắp", "PUNISHED_BY", "sa thải", "", new)])
        self.chunks[3].update(text=new, embed_text=new)
        self.run_all()
        self.assertEqual(sum(c.startswith("<chunk>") for c in self.llm.calls[calls:]), 1)

    def test_fatal_error_stops_but_ordinary_error_continues(self):
        extractor = Extractor(self.work / "x", ONTOLOGY, "fake")
        many = [chunk("Z", str(i), text=f"t{i}") for i in range(1, 60)]
        fatal = FakeLlm(fail=ApiError("sai key", fatal=True))
        with self.assertRaises(ApiError):
            extractor.run(fatal, many, 2, log=lambda *_: None)
        self.assertLess(len(fatal.calls), 10)
        self.assertEqual(len(extractor.run(FakeLlm(fail=ApiError("lỗi")), many[:3], 1, log=lambda *_: None)), 3)

    def test_hub_is_kept_out_of_communities(self):
        entities = {k: {"is_hub": k == "hub"} for k in ["hub", *"abcdef"]}
        edges = {("hub", "PROVIDES", x): 1 for x in "abcdef"}
        edges |= {(a, "PART_OF", b): 1 for a, b in ("ab", "bc", "ca", "de", "ef", "fd")}
        found = [c["members"] for c in community.detect(entities, edges, ONTOLOGY)]
        self.assertEqual(sorted(found), [list("abc"), list("def")])


class PriorityTest(unittest.TestCase):
    def rows(self, *items):
        return [{"source": "a", "type": "T", "target": "b", "document_id": d, "value": v} for d, v in items]

    def test_preferred_source_wins_only_when_values_really_differ(self):
        law, _ = search.apply_priority(self.rows(("LAW", "06 tháng"), ("VDL", "7 tháng")), ["VDL"])
        self.assertEqual([b["value"] for b in law["better"]], ["7 tháng"])
        # Nội quy: lần đầu 6 tháng, lần hai 7 tháng. Luật ghi 6 tháng thì không mâu thuẫn.
        rows = search.apply_priority(self.rows(("LAW", "06 tháng"), ("VDL", "6 tháng"), ("VDL", "7 tháng")), ["VDL"])
        self.assertFalse(any(r["better"] for r in rows))
        self.assertFalse(any(r["better"] for r in search.apply_priority(self.rows(("X", "1"), ("Y", "2")), ["VDL"])))


class MissingTest(unittest.TestCase):
    def explain(self, text, *others):
        _, missing, _ = ReferenceLinker([chunk("A", "1", text=text), *others], ONTOLOGY).link()
        [m] = missing.values()
        return m

    def test_says_why_and_where_to_look_instead(self):
        new = chunk("NEW", "4", text="x", so_hieu="41/2024/QH15")
        old = self.explain("theo Điều 86 của Luật số 58/2014/QH13", new)
        self.assertIn("thay bằng Luật Bảo hiểm xã hội 2024", old["reason"])
        self.assertEqual(old["fallback"], "NEW")
        self.assertEqual(self.explain("theo Điều 86 của Luật số 58/2014/QH13")["fallback"], "")
        part = self.explain("theo Điều 51 của Luật số 41/2024/QH15", new)
        self.assertIn("đã nạp nhưng không có", part["reason"])
        self.assertEqual(part["fallback"], "NEW")


class LlmClientTest(unittest.TestCase):
    SCHEMA = {"type": "object", "required": ["items"], "properties": {"items": {"type": "array"}}}

    def client(self, replies, mode="schema"):
        self.requests = []

        def handler(request):
            self.requests.append(json.loads(request.content))
            reply = replies.pop(0)
            return reply if isinstance(reply, httpx.Response) else httpx.Response(200, json={"choices": [reply]})
        settings = LlmSettings("m", "http://x/v1", 1, 5, mode, None, "secret")
        return LlmClient(settings, httpx.MockTransport(handler), sleep=lambda _: None)

    def test_bad_json_is_asked_again_once(self):
        def msg(t, **kw):
            return {"message": {"content": t}, "finish_reason": "stop", **kw}
        self.assertEqual(self.client([msg("hỏng"), msg('```json\n{"items": []}\n```')], "none")
                         .complete_json("s", "u", self.SCHEMA), {"items": []})
        self.assertEqual(len(self.requests[1]["messages"]), 4)
        self.assertNotIn("temperature", self.requests[0])
        for replies in ([msg("x"), msg("y")], [msg('{"items": [', finish_reason="length")],
                        [{"message": {"content": None, "refusal": "không"}}]):
            with self.assertRaises(ApiError):
                self.client(replies).complete_json("s", "u", self.SCHEMA)

    def test_switch_between_local_and_api(self):
        env = {"LLM_API_KEY": "secret", "LLM_LOCAL_MODEL": "qwen"}
        api = load_llm_settings(None, env)
        self.assertEqual((api.api_key, api.model), ("secret", "gpt-5.4-mini"))
        local = load_llm_settings(None, {**env, "LLM_MODE": "local"})
        self.assertEqual((local.api_key, local.model, local.base_url), ("", "qwen", "http://localhost:11434/v1"))
        for bad in ({}, {"LLM_MODE": "local"}, {"LLM_MODE": "gpu"}):
            with self.assertRaises(ConfigError):
                load_llm_settings(None, bad)
        seen = []

        def handler(request):
            seen.append(request.headers.get("authorization"))
            return httpx.Response(400, text="lỗi mẫu")
        with self.assertRaises(ApiError) as caught:
            LlmClient(local, httpx.MockTransport(handler)).complete_json("s", "u", self.SCHEMA)
        self.assertEqual(seen, [None])
        self.assertIn("lỗi mẫu", str(caught.exception))

    def test_out_of_quota_is_fatal_and_hides_key(self):
        client = self.client([httpx.Response(429, text="insufficient_quota secret")])
        with self.assertRaises(ApiError) as caught:
            client.complete_json("s", "u", self.SCHEMA)
        self.assertTrue(caught.exception.fatal)
        self.assertNotIn("secret", str(caught.exception))
        self.assertEqual(len(self.requests), 1)


@unittest.skipUnless(os.getenv("NEO4J_TEST_URI"), "cần NEO4J_TEST_URI")
class Neo4jTest(PipelineTest):
    def setUp(self):
        super().setUp()
        self.graph = GraphStore(Neo4jSettings(os.environ["NEO4J_TEST_URI"], "neo4j", "neo4j",
                                              os.environ["NEO4J_TEST_PASSWORD"]))
        self.addCleanup(self.graph.close)

    def count(self):
        return self.graph.query("MATCH (n:KG) OPTIONAL MATCH (n)-[r]->() RETURN count(DISTINCT n) AS n, count(r) AS r")

    def test_save_replace_rollback_and_search(self):
        data = self.run_all()
        counts = build.save(self.graph, data, self.vectors, "fake-embed")
        before = self.count()
        self.assertEqual(before[0]["n"], sum(counts.values()))
        build.save(self.graph, data, self.vectors, "fake-embed")
        self.assertEqual(self.count(), before)

        bad = {("Chunk", "NEXT", "Chunk"): [{"a": "A__D1", "b": "không có", "props": {}}]}
        with self.assertRaises(GraphStoreError):
            self.graph.replace({"Chunk": [{"id": "A__D1"}]}, bad)
        self.assertEqual(self.count(), before)

        hit = next(c for c in self.chunks if c["chunk_id"] == "B__D4")
        store = SimpleNamespace(search=lambda text, vector, limit, document=None: [(1.0, hit)])
        context = search.local_context("trộm cắp bị xử lý thế nào", self.embedder, store, self.graph)
        why = {c["id"]: c["why"] for c in context["chunks"]}
        self.assertIn("được dẫn chiếu", why["B__D2"])
        self.assertIn("cùng nói về", why["A__D3"])
        self.assertIn("trộm cắp PUNISHED_BY sa thải", search.format_local(context))
        hit = next(c for c in self.chunks if c["chunk_id"] == "A__D3")
        context = search.local_context("quấy rối", self.embedder, store, self.graph)
        [m] = context["missing"]
        self.assertEqual((m["label"], m["document"], m["reason"]),
                         ("khoản 1 Điều 9", "1/2020/QH14", "văn bản chưa được nạp"))
        # Chỉ tìm thấy chunk của A (6 tháng), nhưng B được ưu tiên nên phải được kéo vào.
        hit = next(c for c in self.chunks if c["chunk_id"] == "A__D1")
        context = search.local_context("nghỉ bao lâu", self.embedder, store, self.graph, facts=1, priority=["B"])
        self.assertIn("B__D2", {c["id"] for c in context["chunks"]})
        self.assertIn("nguồn được ưu tiên ghi khác: 7 tháng", search.format_local(context))
        [found] = search.global_context("chủ đề", self.embedder, self.graph)
        self.assertEqual(found["title"], "Chủ đề")


if __name__ == "__main__":
    unittest.main()
