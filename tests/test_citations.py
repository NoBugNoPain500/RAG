"""Test đối chiếu trích dẫn. Không cần mạng hay model."""
import logging
import sys
import unittest
from datetime import date
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from api_client import ApiError  # noqa: E402
from chat import ChatSession  # noqa: E402
from chat.citations import check, read_evidence, warning  # noqa: E402

BLLD = "Bộ luật Lao động nước Cộng hòa xã hội chủ nghĩa Việt Nam số 45/2019/QH14"
CONTEXT = f"""## Quy tắc khi trả lời
- Ngày áp dụng: 24/12/2026.

## Được dẫn chiếu nhưng chưa có trong dữ liệu
- khoản 1 Điều 9, Luật Việc làm (38/2013/QH13): văn bản chưa được nạp

## Điều khoản

[1] {BLLD}, Chương III > Điều 26
Tiền lương thử việc ít nhất bằng 85%, xem thêm Điều 24 của Bộ luật này.

[2] Nghị định số 39/2016/NĐ-CP quy định chi tiết một số điều của Luật An toàn, vệ sinh lao động, Chương II > Điều 5 > Khoản 1
nội dung

[3] Luật Bảo hiểm xã hội số 58/2014/QH13, Chương III > Điều 60 > Khoản 1 (ĐÃ HẾT HIỆU LỰC từ 01/07/2025)
nội dung

[4] Nội quy Công ty TNHH Van der Leun Việt Nam (01082026_NQLD_VDL), Chương II > Điều 4 > Khoản 7
nội dung

## Quan hệ
- trợ cấp; giá trị: nửa tháng [{BLLD}, Chương III > Điều 46]"""


class CheckTest(unittest.TestCase):
    def wrong(self, answer, question="", trusted=frozenset()):
        return check(answer, read_evidence(CONTEXT, question), trusted).wrong

    def test_supported_forms(self):
        for answer in ("Căn cứ: Điều 26, Bộ luật Lao động số 45/2019/QH14.", "Theo khoản 1 Điều 26 BLLĐ.",
                       "Chương II > Điều 4 > Khoản 7, Nội quy Công ty", "Điều 46 Bộ luật Lao động", "Theo Điều 026.",
                       "Điều 24 Bộ luật Lao động", "Điều 5 Nghị định 39/2016", "Không có trích dẫn nào."):
            self.assertEqual(self.wrong(answer), (), answer)

    def test_invented_article_or_wrong_document(self):
        self.assertEqual(self.wrong("Theo Điều 200 Bộ luật Lao động."), ("Điều 200 (bộ luật lao động)",))
        self.assertEqual(len(self.wrong("Điều 4 Bộ luật Lao động")), 1)
        # Nghị định 39 nhắc tên luật trong tiêu đề, nhưng Điều 5 là của nghị định.
        self.assertEqual(len(self.wrong("Điều 5 Luật An toàn, vệ sinh lao động")), 1)
        self.assertEqual(self.wrong("Điều 200.\nĐiều 200."), ("Điều 200",))

    def test_dates_are_not_documents(self):
        self.assertEqual(self.wrong("Từ 24/12/2026 áp dụng Điều 26."), ())

    def test_missing_article_may_only_be_named_to_say_it_is_missing(self):
        self.assertEqual(self.wrong("Chưa có dữ liệu về Điều 9 Luật Việc làm."), ())
        self.assertEqual(self.wrong("Điều 9 quy định mức đóng 1%."), ("Điều 9",))
        self.assertEqual(self.wrong("Chưa có dữ liệu về Điều 300.", "Điều 300 nói gì?"), ())
        self.assertEqual(self.wrong("Điều 300 cho nghỉ 5 ngày.", "Điều 300 nói gì?"), ("Điều 300",))

    def test_trusted_from_earlier_turns(self):
        self.assertEqual(self.wrong("Điều 113 Bộ luật Lao động", trusted=frozenset({("bộ luật lao động", "113")})), ())

    def test_expired_law_must_be_said(self):
        evidence = read_evidence(CONTEXT)
        silent = check("Điều 60 Luật Bảo hiểm xã hội số 58/2014/QH13.", evidence)
        self.assertEqual(silent.notes, ("văn bản 58/2014 đã hết hiệu lực từ 01/07/2025",))
        self.assertIn("Lưu ý hiệu lực", warning(silent))
        said = check("Điều 60 Luật Bảo hiểm xã hội số 58/2014/QH13, đã hết hiệu lực.", evidence)
        self.assertEqual(warning(said), "")


class SessionTest(unittest.TestCase):
    def ask(self, *answers):
        answers, self.prompts = list(answers), []

        def complete_text(system, user):
            self.prompts.append(user)
            reply = answers.pop(0)
            if isinstance(reply, Exception):
                raise reply
            return reply

        def complete_json(system, user, schema, quick=False):
            return {"question": "q", "route": "local", "scope": "any", "sub_questions": [], "as_of": "",
                    "clarify_question": ""}
        llm = SimpleNamespace(complete_text=complete_text, complete_json=complete_json,
                              settings=SimpleNamespace(mode="api"))
        return ChatSession(llm, lambda query, budget: CONTEXT, lambda: date(2026, 12, 24)).ask("q")

    def setUp(self):
        logging.disable(logging.WARNING)
        self.addCleanup(logging.disable, logging.NOTSET)

    def test_good_answer_costs_nothing_extra(self):
        self.assertEqual(self.ask("85%, Điều 26 Bộ luật Lao động."), "85%, Điều 26 Bộ luật Lao động.")
        self.assertEqual(len(self.prompts), 1)

    def test_wrong_citation_is_fixed_once(self):
        self.assertEqual(self.ask("Điều 200 BLLĐ.", "Điều 26 BLLĐ."), "Điều 26 BLLĐ.")
        self.assertIn("Điều 200", self.prompts[1])

    def test_still_wrong_or_failed_fix_is_flagged(self):
        for second in ("Điều 201 BLLĐ.", ApiError("quá tải")):
            answer = self.ask("Điều 200 BLLĐ.", second)
            self.assertTrue(answer.startswith("Điều 200 BLLĐ."))
            self.assertIn("Chưa đối chiếu được trích dẫn", answer)
            self.assertEqual(len(self.prompts), 2)


if __name__ == "__main__":
    unittest.main()
