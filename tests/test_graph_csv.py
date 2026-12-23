"""Test đường đi qua CSV: chunk -> LLM -> CSV -> graph. Đặt NEO4J_TEST_URI, NEO4J_TEST_PASSWORD để chạy cả phần Neo4j
(CẢNH BÁO: phần đó xóa mọi node nhãn KG, chỉ trỏ vào database thử nghiệm)."""
import contextlib
import io
import json
import os
import re
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

import httpx

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "src"), str(HERE)]
import test_graph as base  # noqa: E402  (dùng lại LLM giả, embedder giả và dữ liệu mẫu)
from api_client import ApiError  # noqa: E402
from graph import build_from_csv, export_csv, tables  # noqa: E402
from llm import LocalLlm  # noqa: E402
from llm.local import PING  # noqa: E402
from vectorstore.index import CHUNK_DIR, load_chunks  # noqa: E402

ONTOLOGY = base.ONTOLOGY
PARTS = ("extractions", "entities", "facts", "edges", "communities", "references", "missing")
quiet = lambda *_: None


class FakeLlm(base.FakeLlm):
    temperature = 0.0
    settings = mock.Mock(concurrency=3)


class TableTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.dir = Path(temp.name)

    def test_difficult_text_survives(self):
        text = 'Dòng 1, "trích"\r\nDòng 2; =SUM(A1)\n| bảng | ố ỹ'
        chunk = base.chunk("L", "1", text=text)
        out = base.answer({"Dòng 1": "ROLE", 'có "nháy", phẩy': "CONCEPT"},
                          [("Dòng 1", "PART_OF", 'có "nháy", phẩy', "", text)])
        entities, relations = tables.extraction_rows(out, chunk, ONTOLOGY)
        tables.write_table(self.dir, "entities", entities)
        tables.write_table(self.dir, "relations", relations)
        self.assertEqual(tables.read_extractions(self.dir), {chunk["chunk_id"]: out})

    def test_dropped_rows_are_written_with_reason(self):
        text = "Người lao động được nghỉ phép 12 ngày"
        out = base.answer({"Người lao động": "ROLE", "nghỉ phép": "BENEFIT", "Điều 5": "CONCEPT"},
                          [("Người lao động", "ENTITLED_TO", "nghỉ phép", v, text) for v in ("12 ngày", "99 ngày")])
        entities, relations = tables.extraction_rows(out, base.chunk("L", "1", text=text), ONTOLOGY)
        self.assertEqual([bool(e["issue"]) for e in entities], [False, False, True])
        self.assertEqual([bool(r["issue"]) for r in relations], [False, True])

    def test_damaged_file_is_refused(self):
        with self.assertRaisesRegex(tables.TableError, "thiếu"):
            tables.read_table(self.dir, "name_pairs")
        for content, message in (("name_a,name_b\nx,y\n", "thiếu cột"),
                                 ("name_a,name_b,same,reason\nx,y\n", "số cột"),
                                 ("name_a,name_b,same,reason\nx,y,no,z,thừa\n", "số cột")):
            (self.dir / "name_pairs.csv").write_text(content, encoding="utf-8")
            with self.assertRaisesRegex(tables.TableError, message):
                tables.read_table(self.dir, "name_pairs")


class RoundTripTest(unittest.TestCase):
    """CSV phải dựng lại đúng graph mà bước xuất đã thấy."""

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.out = Path(temp.name)
        self.csv = self.out / "csv"
        self.chunks, answers = base.corpus()
        self.llm = FakeLlm(answers, same=[("chế độ thai sản", "trợ cấp thai sản")])

    def export(self, **kw):
        original = export_csv.build.assemble

        def spy(*a, **k):
            self.seen = original(*a, **k)
            return self.seen
        with mock.patch.object(export_csv.build, "assemble", spy):
            return export_csv.export(self.chunks, self.llm, base.FakeEmbedder(), self.out, ontology=ONTOLOGY,
                                     log=quiet, **kw)

    def build(self, **kw):
        return build_from_csv.assemble(self.chunks, self.csv, ONTOLOGY, **kw)

    def edit(self, name, change):
        rows = tables.read_table(self.csv, name)
        tables.write_table(self.csv, name, [r for r in rows if change(r) is not False])

    def test_same_graph(self):
        self.assertEqual(self.export(), [])
        data = self.build()
        for part in PARTS:
            self.assertEqual(data[part], self.seen[part], part)
        self.assertEqual(data["errors"], [])
        self.assertTrue(data["communities"])
        self.assertTrue(any("thai sản" in e["name"] and e["aliases"] for e in data["entities"].values()))

    def test_rerun_is_free(self):
        self.export()
        calls = len(self.llm.calls)
        self.export()
        self.assertEqual(len(self.llm.calls), calls)

    def test_trial_then_full_run_equals_one_full_run(self):
        self.export(limit=2)
        with self.assertRaisesRegex(tables.TableError, "2/4 chunk"):
            self.build()
        self.assertEqual(len(self.build(allow_partial=True)["extractions"]), 2)
        self.export()
        self.assertEqual(self.build()["entities"], self.seen["entities"])

    def test_changed_chunk_is_refused(self):
        self.export()
        self.chunks[0]["embed_text"] += " đã sửa"
        with self.assertRaisesRegex(tables.TableError, "đã đổi"):
            self.build()

    def test_one_bad_chunk_is_reported_not_hidden(self):
        lost = self.chunks[1]["embed_text"]
        real = self.llm.complete_json

        def flaky(system, user, schema):
            if user == f"<chunk>\n{lost}\n</chunk>":
                raise ApiError("bị cắt")
            return real(system, user, schema)
        self.llm.complete_json = flaky
        self.assertEqual(len(self.export()), 1)
        status = {r["chunk_id"]: (r["status"], r["error"]) for r in tables.read_table(self.csv, "chunks")}
        self.assertEqual(status[self.chunks[1]["chunk_id"]], ("error", "bị cắt"))
        self.assertEqual(sum(s == "ok" for s, _ in status.values()), 3)

    def test_crash_keeps_partial_csv_and_removes_stale_merges(self):
        self.export()
        self.chunks[0]["embed_text"] = "nội dung mới"
        self.llm.fail = ApiError("server chết", fatal=True)
        with self.assertRaises(ApiError):
            self.export()
        self.assertEqual(sum(r["status"] == "ok" for r in tables.read_table(self.csv, "chunks")), 3)
        with self.assertRaisesRegex(tables.TableError, "name_pairs"):
            self.build(allow_partial=True)

    def test_hand_edits_take_effect(self):
        self.export()
        before = self.build()
        self.edit("name_pairs", lambda r: r.update(same="no"))
        split = self.build()
        self.assertEqual(len(split["entities"]), len(before["entities"]) + 1)
        self.edit("relations", lambda r: r["type"] != "REQUIRES")
        self.assertEqual(len(self.build()["facts"]), len(before["facts"]) - 1)
        self.edit("name_pairs", lambda r: r.update(same="có lẽ"))
        with self.assertRaisesRegex(tables.TableError, "yes, no"):
            self.build()

    def test_community_of_vanished_entity_is_dropped(self):
        self.export()
        self.edit("entities", lambda r: r["name"] != "lập biên bản")
        data = self.build()
        self.assertEqual(data["communities"], [])
        self.assertTrue(any("không còn khớp" in e for e in data["errors"]))

    def test_pick_covers_every_part(self):
        self.assertEqual(export_csv.build.pick(list(range(100)), 4), [0, 25, 50, 75])
        self.assertEqual(export_csv.build.pick([1, 2], 10), [1, 2])

    @unittest.skipUnless(os.environ.get("NEO4J_TEST_URI"), "chưa đặt NEO4J_TEST_URI")
    def test_neo4j(self):
        from graph.store import GraphStore, Neo4jSettings
        self.export()
        data = self.build()
        embedder = base.FakeEmbedder()
        vectors = build_from_csv.resolve.VectorCache(self.out / "v.npz", embedder, embedder.settings)
        store = GraphStore(Neo4jSettings(os.environ["NEO4J_TEST_URI"], "neo4j", "neo4j", os.environ["NEO4J_TEST_PASSWORD"]))
        self.addCleanup(store.close)
        for _ in range(2):  # ghi hai lần vẫn chỉ có một graph
            build_from_csv.build.save(store, data, vectors, "fake")
        for label, part in (("Entity", "entities"), ("Fact", "facts"), ("Community", "communities")):
            [row] = store.query(f"MATCH (n:KG:{label}) RETURN count(n) AS n")
            self.assertEqual(row["n"], len(data[part]), label)
        rows = store.query("MATCH (a:Entity)<-[:SUBJECT]-(f:Fact)-[:OBJECT]->(b:Entity), (f)-[:STATED_IN]->(c:Chunk) "
                           "WHERE f.type = 'ENTITLED_TO' RETURN a.name AS a, f.value AS v ORDER BY v")
        self.assertEqual(rows, [{"a": "người lao động", "v": "6 tháng"}, {"a": "người lao động", "v": "7 tháng"}])


class LocalLlmTest(unittest.TestCase):
    SCHEMA = PING

    def client(self, handler, urls=("http://gpu0/v1", "http://gpu1/v1"), **kw):
        llm = LocalLlm(list(urls), "m", transport=httpx.MockTransport(handler), sleep=lambda _: None, **kw)
        self.addCleanup(llm.close)
        return llm

    def test_request_and_both_gpus_used(self):
        seen, gate = [], threading.Barrier(2, timeout=5)

        def handler(request):
            seen.append((request.url.host, json.loads(request.content), request.headers.get("authorization")))
            gate.wait()  # hai request phải đang chạy cùng lúc
            return httpx.Response(200, json={"choices": [{"message": {"content": '{"answer": "x"}'}}]})
        llm = self.client(handler, extra={"reasoning_effort": "none"})
        threads = [threading.Thread(target=llm.complete_json, args=("s", "u", self.SCHEMA)) for _ in range(2)]
        [t.start() for t in threads]
        [t.join() for t in threads]
        self.assertEqual({h for h, _, _ in seen}, {"gpu0", "gpu1"})
        body = seen[0][1]
        self.assertEqual((body["temperature"], body["max_tokens"], body["reasoning_effort"]), (0.0, 4096, "none"))
        self.assertEqual(body["response_format"]["json_schema"]["schema"], self.SCHEMA)
        self.assertIn("JSON Schema", body["messages"][0]["content"])
        self.assertIsNone(seen[0][2])

    def test_too_long_is_refused_before_sending(self):
        llm = self.client(lambda r: self.fail("không được gửi"), context=8192)
        with self.assertRaisesRegex(ApiError, "context"):
            llm.complete_json("s", "x" * 9000, self.SCHEMA)

    def test_check_asks_every_server(self):
        hosts = []

        def handler(request):
            hosts.append(request.url.host)
            ok = request.url.host == "gpu0"
            return httpx.Response(200 if ok else 404, json={"choices": [{"message": {"content": '{"answer": "x"}'}}]})
        with self.assertRaises(ApiError):
            self.client(handler).check()
        self.assertEqual(hosts, ["gpu0", "gpu1"])


class FakeServer(BaseHTTPRequestHandler):
    """Nói giao thức OpenAI; "trích xuất" bằng cách dò từ khóa."""
    WORDS = {"người lao động": "ROLE", "người sử dụng lao động": "ROLE", "công ty": "ORGANIZATION",
             "tai nạn lao động": "CONDITION", "bệnh nghề nghiệp": "CONDITION", "trợ cấp": "BENEFIT",
             "bồi thường": "BENEFIT", "sa thải": "SANCTION", "khiển trách": "SANCTION", "mật khẩu": "ASSET",
             "thai sản": "BENEFIT", "chế độ thai sản": "BENEFIT", "huấn luyện": "PROCEDURE", "tiền lương": "BENEFIT"}

    keys = set()

    def do_POST(self):
        self.keys.add(self.headers.get("authorization"))
        body = json.loads(self.rfile.read(int(self.headers["content-length"])))
        need = body["response_format"]["json_schema"]["schema"]["required"]
        user = body["messages"][1]["content"]
        if "entities" in need:
            text = user[len("<chunk>\n"):-len("\n</chunk>")]
            names = [w for w in self.WORDS if w in text.lower()]
            line = max(text.splitlines(), key=len)
            words = re.findall(r"[^\W\d_]+", line)  # thêm tên riêng của chunk, nếu không mọi thứ đều là hub
            names += [n for i in range(0, 12, 3) if (n := " ".join(words[i:i + 3])) and n.lower() not in names]
            names = list(dict.fromkeys(names))
            answer = base.answer({n: self.WORDS.get(n, "CONCEPT") for n in names},
                                 [(a, "RELATED_TO", b, "", line) for a, b in zip(names, names[1:])])
        elif "results" in need:
            answer = {"results": [{"pair": int(n), "same": False, "reason": "khác"}
                                  for n in re.findall(r"^(\d+)\. A:", user, re.M)]}
        elif "findings" in need:
            answer = {"title": "Chủ đề", "summary": "Tóm tắt", "findings": [{"text": "Ý", "facts": ["F1"]}]}
        else:
            answer = {"answer": "Hà Nội"}
        data = json.dumps({"choices": [{"message": {"content": json.dumps(answer)}, "finish_reason": "stop"}]}).encode()
        self.send_response(200)
        self.send_header("content-length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *_):
        pass


@unittest.skipUnless(list(CHUNK_DIR.glob("*.jsonl")), "chưa có output/chunks")
class RealDataTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.out = Path(temp.name)
        FakeServer.keys.clear()

    def serve(self):
        server = ThreadingHTTPServer(("127.0.0.1", 0), FakeServer)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        return f"http://127.0.0.1:{server.server_port}/v1"

    def test_without_urls_uses_llm_from_env(self):
        env = {"LLM_MODE": "api", "LLM_API_KEY": "khoa-gia", "LLM_BASE_URL": self.serve(), "LLM_MODEL": "m-api",
               "LLM_JSON_MODE": "schema"}
        embedder = base.FakeEmbedder()
        embedder.close = quiet
        with mock.patch.object(export_csv, "create_embedder", lambda _: embedder), mock.patch.dict(os.environ, env), \
                contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(export_csv.main(["--out", str(self.out), "--limit", "5"]), 0)
        self.assertEqual(FakeServer.keys, {"Bearer khoa-gia"})
        rows = tables.read_table(self.out / "csv", "chunks")
        self.assertEqual({r["model"] for r in rows}, {"m-api"})
        self.assertEqual(sum(r["status"] == "ok" for r in rows), 5)

    def test_both_commands_on_real_chunks(self):
        out, urls = self.out, [self.serve(), self.serve()]
        embedder = base.FakeEmbedder()
        embedder.close = quiet
        said = io.StringIO()
        with mock.patch.object(export_csv, "create_embedder", lambda _: embedder), \
                contextlib.redirect_stdout(said), contextlib.redirect_stderr(said):
            self.assertEqual(export_csv.main(["--out", str(out), "--urls", ",".join(urls), "--model", "m"]), 0, said.getvalue())
            self.assertEqual(build_from_csv.main(["--csv", str(out / "csv"), "--check"]), 0, said.getvalue())
        chunks = load_chunks(CHUNK_DIR)
        data = build_from_csv.assemble(chunks, out / "csv", ONTOLOGY)
        self.assertEqual(data["errors"], [])
        self.assertEqual(len(data["extractions"]), sum(c["is_leaf"] for c in chunks))
        self.assertTrue(data["facts"] and data["communities"] and data["references"])
        # Mọi cạnh phải có đủ hai đầu, nếu không Neo4j sẽ hủy cả lần ghi.
        nodes, edges = build_from_csv.build.to_rows(
            data["chunks"], data["references"], data["missing"], data["entities"], data["facts"], data["edges"],
            data["communities"], [[0.0]] * len(data["communities"]), "x")
        ids = {label: {n["id"] for n in rows} for label, rows in nodes.items()}
        for (a, name, b), rows in edges.items():
            self.assertTrue(all(r["a"] in ids[a] and r["b"] in ids[b] for r in rows), name)


if __name__ == "__main__":
    unittest.main()
