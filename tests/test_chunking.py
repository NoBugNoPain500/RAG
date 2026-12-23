"""Chạy từ thư mục gốc dự án: python -m unittest discover tests"""
import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from chunking.cli import chunk_text, main  # noqa: E402
from chunking.parser import DocumentError  # noqa: E402
from chunking.validate import validate  # noqa: E402

FM = "---\ndocument_id: T\ntitle: Luật thử\n---\n"
FILES = {"LAW_ATVSLD_2015": "LAW_ATVSLD_2015_84_2015_QH13.md", "VDL_NOIQUY_2026_08": "VDL_NOIQUY_2026_08.md",
         "LAW_BHXH_2024": "LAW_BHXH_2024_41_2024_QH15.md",
         "DATA_IT_2025_2026": "DATA_IT_91_2025_356_2025_116_2025.md"}


def chunk(body, max_words=300):
    doc, chunks, warnings, checks = chunk_text(FM + body, "t.md", max_words)
    failed = [c for c in checks if not c["ok"]]
    assert not failed, failed
    return {c["chunk_id"]: c for c in chunks}, warnings


def words(prefix, n):
    return " ".join(f"{prefix}{i}" for i in range(n))


class RealData(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.docs = {}
        for doc_id, name in FILES.items():
            text = (ROOT / "data" / name).read_text(encoding="utf-8")
            doc, chunks, warnings, checks = chunk_text(text, name, 300)
            cls.docs[doc_id] = ({c["chunk_id"]: c for c in chunks}, checks)

    def get(self, doc_id, suffix):
        return self.docs[doc_id][0][f"{doc_id}__{suffix}"]

    def test_ac01_article_counts(self):
        got = {d: sum(c["level"] == "dieu" for c in cs.values()) for d, (cs, _) in self.docs.items()}
        self.assertEqual(got, {"LAW_ATVSLD_2015": 93, "VDL_NOIQUY_2026_08": 45,
                               "LAW_BHXH_2024": 11, "DATA_IT_2025_2026": 5})

    def test_ac02_ac03_ac04_all_checks_pass_at_several_limits(self):
        for name in FILES.values():
            text = (ROOT / "data" / name).read_text(encoding="utf-8")
            for limit in (40, 100, 200, 260, 300, 400):
                with self.subTest(file=name, limit=limit):
                    checks = chunk_text(text, name, limit)[3]
                    self.assertEqual([c for c in checks if not c["ok"]], [])

    def test_ac05_article_under_muc(self):
        path = self.get("LAW_ATVSLD_2015", "D35")["ref_path"]
        self.assertEqual([(p["type"], p["number"]) for p in path],
                         [("chuong", "III"), ("dieu", "35")])
        self.assertIn("[Mục 1.", path[-1]["title"])  # bản hiện tại ghi Mục trong tên Điều

    def test_ac06_article_38(self):
        k2 = self.get("VDL_NOIQUY_2026_08", "D38__K2")
        self.assertEqual([i.split("__")[-1] for i in k2["child_ids"]], ["P_a-b", "P_c", "P_d", "P_e-g", "P_h"])
        c = self.get("VDL_NOIQUY_2026_08", "D38__K2__P_c")
        self.assertTrue(c["prev_id"].endswith("P_a-b") and c["next_id"].endswith("P_d"))
        self.assertIn("Quy định công tác trong nước", c["embed_text"])

    def test_ac07_points_without_clause(self):
        ids = self.get("VDL_NOIQUY_2026_08", "D28__K1")["child_ids"]
        self.assertTrue(ids and all("__P_" in i for i in ids))

    def test_ac08_tail(self):
        self.assertTrue(self.get("VDL_NOIQUY_2026_08", "D30__TAIL")["text"].startswith("Lưu ý:"))
        self.assertNotIn("Lưu ý:", self.get("VDL_NOIQUY_2026_08", "D30__K10")["text"])

    def test_ac09_numbering(self):
        internal = self.get("LAW_BHXH_2024", "D3")
        self.assertEqual(internal["numbering"], "internal")
        self.assertIn("đánh số nội bộ", internal["citation"])
        self.assertEqual(self.get("LAW_BHXH_2024", "D42")["numbering"], "official")


class Cli(unittest.TestCase):
    def run_cli(self, folder, *args):
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()) as err:
            code = main(["--input", str(folder), "--output", str(Path(folder) / "out"), *args])
        return code, err.getvalue()

    def test_ac10_deterministic(self):
        with tempfile.TemporaryDirectory() as tmp:
            runs = []
            for _ in range(2):
                with contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(main(["--input", str(ROOT / "data"), "--output", tmp]), 0)
                runs.append({p.name: p.read_bytes() for p in Path(tmp).rglob("*.*") if p.is_file()})
            self.assertEqual(runs[0], runs[1])

    def test_ac11_missing_document_id(self):
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "hong.md").write_text("---\ntitle: x\n---\n### Điều 1. A\nB\n", encoding="utf-8")
            Path(tmp, "tot.md").write_text(FM + "### Điều 1. A\nB\n", encoding="utf-8")
            code, err = self.run_cli(tmp)
            self.assertNotEqual(code, 0)
            self.assertIn("hong.md", err)
            self.assertEqual([p.name for p in Path(tmp, "out/chunks").iterdir()], ["T.jsonl"])

    def test_duplicate_document_id_does_not_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            for name in "ab":
                Path(tmp, f"{name}.md").write_text(FM + f"### Điều 1. A\nfile {name}\n", encoding="utf-8")
            code, err = self.run_cli(tmp)
            self.assertNotEqual(code, 0)
            self.assertIn("b.md", err)
            row = json.loads(Path(tmp, "out/chunks/T.jsonl").read_text(encoding="utf-8"))
            self.assertEqual(row["text"], "file a")


class Rules(unittest.TestCase):
    def test_duplicate_article_is_error(self):
        with self.assertRaisesRegex(DocumentError, "T__D1.*dòng 5.*dòng 7"):
            chunk("### Điều 1. A\nx\n### Điều 1. B\ny\n")

    def test_dd_point_and_point_i_versus_roman_i(self):
        c, _ = chunk("### Điều 1. A\n1. Gồm:\n   - d) một hai\n   - đ) ba bốn\n   - i) năm sáu\n"
                     "2. Gồm:\n   - i. một hai ba\n   - ii. bốn năm sáu\n", 4)
        self.assertTrue({"T__D1__K1__P_d", "T__D1__K1__P_dd", "T__D1__K1__P_i",
                         "T__D1__K2__T_i"} <= set(c))

    def test_long_table_repeats_header_for_embedding_only(self):
        rows = "".join(f"| r{i} | v{i} |\n" for i in range(30))
        c, _ = chunk("### Điều 1. A\n| Cột | Trị |\n| --- | --- |\n" + rows, 40)
        second = c["T__D1__X02"]
        self.assertIn("| Cột | Trị |", second["embed_text"])
        self.assertNotIn("Cột", second["text"])

    def test_sentence_split_before_accented_capital(self):
        c, _ = chunk(f"### Điều 1. A\n{words('a', 8)}. Đây {words('b', 8)}. Ếch {words('c', 8)}.\n", 10)
        self.assertEqual([c[i]["text"].split()[0] for i in c["T__D1"]["child_ids"]], ["a0", "Đây", "Ếch"])

    def test_oversized_sentence_is_kept_with_warning(self):
        c, warnings = chunk(f"### Điều 1. A\n{words('a', 50)}\n", 10)
        self.assertTrue(c["T__D1"]["is_leaf"])
        self.assertIn("một câu dài 50 từ", warnings[0]["message"])

    def test_paragraph_between_clauses_stays_with_its_clause(self):
        c, _ = chunk("### Điều 1. A\n1. một hai\n\nđoạn tiếp\n\n2. ba bốn\n", 4)
        self.assertIn("đoạn tiếp", c["T__D1__K1"]["text"])

    def test_suspicious_marker_and_numbering_gap_are_reported(self):
        _, warnings = chunk("### Điều 1. A\n1. x\n3. y\na) thiếu gạch\n**Điều 2.** không phải header\n")
        text = " ".join(w["message"] for w in warnings)
        self.assertIn("số khoản nhảy", text)
        self.assertIn("a) thiếu gạch", text)
        self.assertIn("**Điều 2.**", text)

    def test_clause_headers_belong_to_the_article(self):
        c, _ = chunk("### Điều 1. A\n\n#### Khoản 1\n\n1. một hai\n\n#### Khoản 2. Tên\n\n2. ba bốn\n", 4)
        self.assertEqual(set(c), {"T__D1", "T__D1__K1", "T__D1__K2"})
        self.assertEqual(c["T__D1__K2"]["ref_path"][-1], {"type": "khoan", "number": "2", "title": "Tên"})
        c, _ = chunk("### Điều 1. A\n\n#### Khoản 1\n\n1. một hai\n")
        self.assertEqual((list(c), c["T__D1"]["text"]), (["T__D1"], "1. một hai"))

    def test_clause_number_only_in_header_is_not_lost(self):
        c, _ = chunk("### Điều 1. A\n#### Khoản 1\nmột hai\n#### Khoản 2\n- a) ba\n- b) bốn\n")
        self.assertEqual(c["T__D1"]["child_ids"], ["T__D1__K1", "T__D1__K2"])
        self.assertIn("Khoản 2", c["T__D1__K2"]["citation"])

    def test_quoted_clauses_get_a_suffix(self):
        c, warnings = chunk("### Điều 1. A\n#### Khoản 1\n1. sửa như sau:\n1. trích dẫn\n"
                            "#### Khoản 2\n2. trích hai\n#### Khoản 2\n2. khoản thật\n", 6)
        self.assertEqual(c["T__D1"]["child_ids"], ["T__D1__K1", "T__D1__K2", "T__D1__K2_2"])
        self.assertIn("trích dẫn", c["T__D1__K1"]["text"])
        self.assertTrue(any("số bị lặp" in w["message"] for w in warnings))

    def test_roman_items_at_same_indent_belong_to_their_point(self):
        c, _ = chunk("### Điều 1. A\n1. Mức\n- a) Phụ cấp\n- i. một hai\n  - ii. ba bốn\n- b) năm sáu\n", 5)
        self.assertEqual(c["T__D1__K1"]["child_ids"], ["T__D1__K1__P_a", "T__D1__K1__P_b"])
        self.assertIn("- a) Phụ cấp\n- i.", c["T__D1__K1__P_a__T_i"]["embed_text"])

    def test_validator_detects_damage(self):
        doc, chunks, _, _ = chunk_text(FM + "### Điều 1. A\n1. một hai\n2. ba bốn\n", "t.md", 4)
        chunks[1]["text"] = "1. một"
        chunks[1]["next_id"] = None
        failed = [c["name"] for c in validate(chunks, doc.source_lines, doc.body_start, 4) if not c["ok"]]
        self.assertIn("Không mất, không lặp nội dung", failed)
        self.assertIn("Liên kết cha/con/trước/sau khớp hai chiều", failed)


if __name__ == "__main__":
    unittest.main()
