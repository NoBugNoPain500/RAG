"""Chấm bước hiểu câu hỏi và truy xuất trên eval/cau-hoi.json: python -m retrieval.evaluate [--rerank colbert llm off]

gold: mỗi phần tử là một ý phải có, gồm các chunk thay thế được cho nhau.
Kết quả hiểu câu hỏi được lưu lại, nên so các cách rerank không tốn thêm lượt gọi và cùng đầu vào.
"""
import argparse
import hashlib
import json
import logging
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from datetime import date

from chat.understand import PROMPT, Query, understand
from embedding import create_embedder, load_settings
from embedding.config import ENV_FILE
from graph.store import GraphStore, load_neo4j_settings
from llm import SwitchableLlm
from vectorstore.store import ChunkStore, load_qdrant_settings, open_client

from .pipeline import Retriever
from .rerank import create_reranker

FILE = ENV_FILE.parent / "eval" / "cau-hoi.json"
CACHE = ENV_FILE.parent / "output" / "eval"


def understand_all(llm, items, today, per_minute):
    """Trả về [Query]. Câu nào LLM lỗi thì không lưu, lần chạy sau hỏi lại."""
    key = hashlib.sha256(f"{PROMPT}{llm.settings.model}{today}".encode()).hexdigest()[:12]
    path = CACHE / f"hieu-cau-hoi-{key}.json"
    saved = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}

    lock, turn = threading.Lock(), [0.0]

    def wait():
        with lock:
            now = time.monotonic()
            turn[0] = max(turn[0] + 60 / per_minute, now)
            delay = turn[0] - now
        time.sleep(delay)

    def one(item):
        name = item.get("history", "") + "|" + item["question"]
        if name not in saved:
            wait()
            start, failed = time.monotonic(), []

            class Watch:
                def complete_json(self, *a, **k):
                    try:
                        return llm.complete_json(*a, **k)
                    except Exception:
                        failed.append(1)
                        raise
            q = understand(Watch(), item.get("history", ""), item["question"], today)
            row = {**asdict(q), "as_of": q.as_of.isoformat(), "seconds": round(time.monotonic() - start, 2)}
            if failed:
                return row
            saved[name] = row
        return saved[name]

    with ThreadPoolExecutor(3) as pool:
        rows = list(pool.map(one, items))
    CACHE.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(saved, ensure_ascii=False, indent=1), encoding="utf-8")
    return rows


def to_query(row):
    row = {k: v for k, v in row.items() if k != "seconds"}
    return Query(**{**row, "as_of": date.fromisoformat(row["as_of"]), "subs": tuple(map(tuple, row["subs"]))})


def rank(ids, group):
    return next((n for n, i in enumerate(ids, 1) if any(i == g or i.startswith(g + "__") for g in group)), None)


def report(name, items, found, seconds, verbose):
    ranks = [[rank(ids, group) for group in item["gold"]] for item, ids in zip(items, found)]
    first = [min((r for r in rs if r), default=None) for rs in ranks]
    n = len(items)
    print(f"{name:20} hạng 1: {sum(r == 1 for r in first)}/{n}  trong 5 đầu: {sum(bool(r) and r <= 5 for r in first)}/{n}  "
          f"đủ mọi ý: {sum(all(rs) for rs in ranks)}/{n}  MRR {sum(1 / r for r in first if r) / n:.2f}  "
          f"{sum(seconds) / n:.2f} giây/câu, lâu nhất {max(seconds):.2f}", flush=True)
    if verbose:
        for item, rs in zip(items, ranks):
            if not all(rs) or min(rs) > 1:
                print(f"    {rs} {item['question']}")


def main(argv=None):
    p = argparse.ArgumentParser(description="Chấm bước hiểu câu hỏi và truy xuất")
    p.add_argument("--rerank", nargs="*", choices=("colbert", "llm", "off"), default=["off", "colbert"])
    p.add_argument("--today", type=date.fromisoformat, default=date(2026, 12, 24), help="đáp án được soạn cho ngày này")
    p.add_argument("--per-minute", type=int, default=12, help="số lượt gọi LLM mỗi phút khi phân tích câu hỏi")
    p.add_argument("-v", "--verbose", action="store_true", help="in các câu chưa đứng đầu")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    logging.getLogger("api_client").setLevel(logging.ERROR)
    items = json.loads(FILE.read_text(encoding="utf-8"))
    llm = SwitchableLlm()
    rows = understand_all(llm, items, args.today, args.per_minute)
    wrong = [(i["question"], r["route"]) for i, r in zip(items, rows) if r["route"] not in i["route"]]
    dates = [(i["question"], r["as_of"]) for i, r in zip(items, rows)
             if i["gold"] and r["as_of"] != i.get("as_of", args.today.isoformat())]
    print(f"Phân loại đúng {len(items) - len(wrong)}/{len(items)}; sai: {wrong}\nSai mốc thời gian: {dates}")
    pairs = [(i, to_query(r)) for i, r in zip(items, rows) if i["gold"]]
    items, queries = [i for i, _ in pairs], [q for _, q in pairs]

    settings, qdrant = load_settings(), load_qdrant_settings()
    client, graph, embedder = open_client(qdrant), GraphStore(load_neo4j_settings()), create_embedder(settings)
    chunks = ChunkStore(client, qdrant.collection, settings)

    def measure(name, find, pause=0):
        found, seconds = [], []
        find(queries[0])  # lượt đầu chậm do nạp, không tính
        for q in queries:
            time.sleep(pause)  # không tính vào thời gian đo
            start = time.monotonic()
            found.append(find(q))
            seconds.append(time.monotonic() - start)
        report(name, items, found, seconds, args.verbose)

    measure("chỉ câu viết lại", lambda q: [c["chunk_id"] for _, c in
                                           chunks.search(q.question, embedder.embed_query(q.question), 5)])
    for mode in args.rerank:
        reranker = create_reranker(mode, client, qdrant.collection, llm)
        if mode != "off" and reranker is None:
            continue
        r = Retriever(embedder, chunks, graph, reranker)
        measure("mới, rerank " + mode, lambda q: [c["chunk_id"] for c in r.select(q)],
                60 / args.per_minute if mode == "llm" else 0)
    for x in (embedder, graph, client, llm):
        x.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
