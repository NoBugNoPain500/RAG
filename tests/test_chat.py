"""Test nén hội thoại với LLM giả."""
import json
import logging
import sys
import unittest
from datetime import date
from pathlib import Path
from types import SimpleNamespace

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from api_client import ApiError  # noqa: E402
from chat import ChatMemory  # noqa: E402
from chat import ChatSession  # noqa: E402
from chat.__main__ import command  # noqa: E402
from embedding import ConfigError  # noqa: E402
from llm import LlmClient, SwitchableLlm, load_llm_settings  # noqa: E402
from chat.understand import parse_as_of, understand  # noqa: E402
from chat.memory import MAX_TURNS, SUMMARY_CHARS  # noqa: E402


class FakeLlm:
    def __init__(self):
        self.prompts, self.down, self.extra = [], False, {}

    def complete_json(self, system, user, schema):
        self.prompts.append(user)
        if self.down:
            raise ApiError("hỏng")
        return {"summary": f"khối {len(self.prompts)}", "user_facts": [], "references": [], **self.extra}


def fill(memory, start, stop):
    for i in range(start, stop + 1):
        memory.add(f"hỏi-{i}.", f"đáp-{i}.")


class ChatMemoryTest(unittest.TestCase):
    def setUp(self):
        self.llm = FakeLlm()
        self.memory = ChatMemory(self.llm)
        logging.disable(logging.WARNING)
        self.addCleanup(logging.disable, logging.NOTSET)

    def test_empty(self):
        self.assertEqual(self.memory.context(), "")

    def test_five_turns_stay_verbatim(self):
        fill(self.memory, 1, 5)
        self.assertEqual(self.llm.prompts, [])
        self.assertIn("hỏi-1.", self.memory.context())

    def test_sixth_turn_compacts_the_first_five(self):
        fill(self.memory, 1, 6)
        self.assertEqual(len(self.llm.prompts), 1)
        self.assertIn("đáp-5.", self.llm.prompts[0])
        self.assertNotIn("hỏi-6.", self.llm.prompts[0])
        context = self.memory.context()
        self.assertIn("khối 1", context)
        self.assertNotIn("hỏi-5.", context)
        self.assertIn("hỏi-6.", context)

    def test_window_never_exceeds_limit(self):
        for i in range(1, 41):
            fill(self.memory, i, i)
            covered = len(self.memory.blocks) * 5 + len(self.memory.turns)
            self.assertLessEqual(covered, MAX_TURNS)
            self.assertGreaterEqual(covered, min(i, 11))
        self.assertEqual(len(self.llm.prompts), 7)  # mỗi lượt chỉ được nén một lần
        self.assertNotIn("khối 5", self.memory.context())

    def test_failure_keeps_turns_then_recovers(self):
        self.llm.down = True
        fill(self.memory, 1, 7)
        self.assertIn("hỏi-1.", self.memory.context())
        self.llm.down = False
        fill(self.memory, 8, 8)
        self.assertEqual((len(self.memory.blocks), len(self.memory.turns)), (1, 3))

    def test_long_outage_stays_bounded(self):
        fill(self.memory, 1, 11)
        self.llm.down = True
        for i in range(12, 40):
            fill(self.memory, i, i)
            self.assertLessEqual(len(self.memory.blocks) * 5 + len(self.memory.turns), MAX_TURNS)
        self.assertIn("hỏi-39.", self.memory.context())

    def test_output_is_bounded_and_invented_references_dropped(self):
        self.llm.extra = {"summary": "x" * 9000, "user_facts": ["hợp đồng 12 tháng"],
                          "references": ["điều 35  BLLĐ 2019", "Điều 999"]}
        self.memory.add("Theo Điều 35 BLLĐ 2019 thì sao?", "a" * 50000)
        fill(self.memory, 2, 6)
        block = self.memory.blocks[0]
        self.assertLess(len(block["summary"]), SUMMARY_CHARS + 10)
        self.assertEqual(block["references"], ["điều 35  BLLĐ 2019"])
        self.assertLess(len(self.llm.prompts[0]), 20000)
        self.assertIn("hợp đồng 12 tháng", self.memory.context())

    def test_empty_summary_is_not_accepted(self):
        self.llm.extra = {"summary": " "}
        fill(self.memory, 1, 6)
        self.assertEqual((len(self.memory.blocks), len(self.memory.turns)), (0, 6))


PLAIN = {"question": "câu đầy đủ", "route": "local", "scope": "any", "sub_questions": [], "as_of": "",
         "clarify_question": ""}
TODAY = date(2026, 12, 24)


class UnderstandTest(unittest.TestCase):
    def ask(self, error=None, **data):
        def complete_json(system, user, schema, quick=False):
            self.assertTrue(quick)
            self.user = user
            if error:
                raise error
            return {**PLAIN, **data}
        return understand(SimpleNamespace(complete_json=complete_json), "lịch sử", "câu gốc", TODAY)

    def setUp(self):
        logging.disable(logging.WARNING)
        self.addCleanup(logging.disable, logging.NOTSET)

    def test_temporary_error_falls_back_but_bad_key_does_not(self):
        q = self.ask(ApiError("quá tải"))
        self.assertEqual((q.question, q.route, q.as_of), ("câu gốc", "local", TODAY))
        with self.assertRaises(ApiError):
            self.ask(ApiError("sai key", fatal=True))

    def test_unusable_output_means_plain_search(self):
        for bad in ({"route": "lạ"}, {"question": " "}, {"route": "clarify"}, {"question": ["x"]}):
            q = self.ask(**bad)
            self.assertEqual((q.question, q.route), ("câu gốc", "local"), bad)
        self.assertEqual(self.ask(scope="lạ", sub_questions="x").scope, "any")

    def test_sub_questions_are_bounded_and_single_one_ignored(self):
        def sub(*names):
            return [{"question": n, "scope": "law"} for n in names]
        self.assertEqual(self.ask(sub_questions=sub("a")).subs, ())
        self.assertEqual(self.ask(sub_questions=sub("a", "a")).subs, ())
        self.assertEqual(len(self.ask(sub_questions=sub(*"abcde")).subs), 3)
        self.assertEqual(self.ask(sub_questions=[*sub("a", "b"), 5]).subs, (("a", "law"), ("b", "law")))

    def test_prompt_has_history_and_today(self):
        self.ask()
        self.assertIn("2026-12-24", self.user)
        self.assertIn("lịch sử", self.user)

    def test_as_of(self):
        for text, expected in (("", TODAY), ("2026", TODAY), ("2026-12", TODAY), ("2027", date(2027, 1, 1)),
                               ("2024", date(2024, 12, 31)), ("2025-02", date(2025, 2, 28)),
                               ("2025-06-30", date(2025, 6, 30)), ("năm sau", TODAY), ("2026-13", TODAY)):
            self.assertEqual(parse_as_of(text, TODAY), expected, text)


ENV = {"LLM_MODE": "local", "LLM_LOCAL_BASE_URL": "http://may-local/v1", "LLM_LOCAL_MODEL": "m-local",
       "LLM_API_KEY": "khoa-gia", "LLM_BASE_URL": "http://dich-vu/v1", "LLM_MODEL": "m-api"}


class SwitchTest(unittest.TestCase):
    def setUp(self):
        self.requests, self.status, self.searched, self.understood = [], 200, [], {}
        self.env = dict(ENV)

        def handler(request):
            body = json.loads(request.content)
            self.requests.append((request.url.host, body["model"], request.headers.get("authorization"), body))
            text = json.dumps({**PLAIN, **self.understood}) if "response_format" in body else "<think>nghĩ</think>trả lời"
            return httpx.Response(self.status, json={"choices": [{"message": {"content": text}}]})

        self.llm = SwitchableLlm(load=lambda **k: load_llm_settings(None, self.env, **k),
                                 make=lambda s: LlmClient(s, httpx.MockTransport(handler), sleep=lambda _: None))
        self.addCleanup(self.llm.close)
        self.session = ChatSession(self.llm, self.retrieve, lambda: date(2026, 12, 24))

    def retrieve(self, query, budget):
        self.searched.append(query)
        return "Điều 1 " + "x" * 200000

    def test_routes(self):
        for route, calls, searched in (("out", 1, 0), ("clarify", 1, 0), ("chat", 2, 0), ("local", 2, 1), ("global", 2, 1)):
            self.requests.clear(), self.searched.clear()
            self.understood = {"route": route, "clarify_question": "Hành vi nào?" if route == "clarify" else ""}
            answer = self.session.ask("câu " + route)
            self.assertEqual((len(self.requests), len(self.searched)), (calls, searched), route)
            self.assertEqual("Hành vi nào?" in answer, route == "clarify")
        context = self.session.memory.context()
        self.assertIn("Hành vi nào?", context)  # để hiểu câu trả lời ngắn ở lượt sau
        self.assertNotIn("câu out", context)

    def test_switch_mid_conversation_keeps_history_and_key_stays_home(self):
        self.assertEqual(self.session.ask("câu một"), "trả lời")
        self.assertIn("dich-vu", command("/api", self.llm))
        self.session.ask("còn cái đó?")
        self.assertIn("m-khac", command("/local m-khac", self.llm))
        self.session.ask("câu ba")
        self.assertEqual([r[:3] for r in self.requests],
                         [("may-local", "m-local", None)] * 2 + [("dich-vu", "m-api", "Bearer khoa-gia")] * 2
                         + [("may-local", "m-khac", None)] * 2)
        self.assertEqual([(q.original, q.question) for q in self.searched],
                         [("câu một", "câu đầy đủ"), ("còn cái đó?", "câu đầy đủ"), ("câu ba", "câu đầy đủ")])
        self.assertIn("câu một", self.requests[3][3]["messages"][1]["content"])

    def test_bad_config_keeps_current_llm_then_env_is_reread(self):
        key = self.env.pop("LLM_API_KEY")
        self.assertIn("Chưa đổi được", command("/api", self.llm))
        self.assertEqual(self.llm.settings.mode, "local")
        self.env["LLM_API_KEY"] = key
        command("/api", self.llm)
        self.assertEqual(self.llm.settings.mode, "api")
        self.assertNotIn(key, command("/llm", self.llm))

    def test_failed_turn_is_not_remembered_and_never_falls_back(self):
        self.status = 401
        with self.assertRaises(ApiError):
            self.session.ask("câu một")
        self.assertEqual(self.session.memory.context(), "")
        self.assertEqual({r[0] for r in self.requests}, {"may-local"})

    def test_prompt_fits_each_mode(self):
        for i in range(4):
            self.session.memory.add("h", "đ" * 9000)
        for mode, limit in (("local", 22000), ("api", 100000)):
            self.llm.use(mode)
            self.session.ask("câu hỏi cuối")
            messages = self.requests[-1][3]["messages"]
            self.assertLessEqual(sum(len(m["content"]) for m in messages), limit)
            self.assertIn("câu hỏi cuối", messages[1]["content"])

    def test_explicit_mode_overrides_env(self):
        self.assertEqual(load_llm_settings(None, ENV, mode="api").model, "m-api")
        with self.assertRaises(ConfigError):
            load_llm_settings(None, ENV, mode="gpu")


if __name__ == "__main__":
    unittest.main()
