"""Hỏi đáp trong terminal: python -m chat [--llm local|api] [--model TÊN]"""
import argparse
import logging
import sys

from api_client import ApiError
from embedding import ConfigError, create_embedder, load_settings
from graph.ontology import Ontology
from graph.search import format_local, local_context, rules
from graph.store import GraphStore, GraphStoreError, load_neo4j_settings
from llm import SwitchableLlm
from vectorstore.store import ChunkStore, StoreError, load_qdrant_settings, open_client

from .session import ChatSession

ERRORS = (ApiError, ConfigError, StoreError, GraphStoreError, OSError)
HELP = """Lệnh:
  /local [model]   chuyển sang LLM trên máy
  /api [model]     chuyển sang dịch vụ dùng API key
  /llm             xem LLM đang dùng
  /thoat           thoát"""


def command(line, llm):
    """Xử lý một dòng bắt đầu bằng /. Trả về chữ cần in."""
    name, _, model = line[1:].partition(" ")
    name, model = name.lower(), model.strip() or None
    if name == "llm":
        return "Đang dùng: " + llm.describe()
    if name not in ("local", "api"):
        return HELP
    before = llm.settings.mode
    try:
        llm.use(name, model)
    except ConfigError as exc:
        return f"Chưa đổi được: {exc}. Vẫn dùng: {llm.describe()}"
    note = ""
    if name == "api" and before == "local":
        note = "\nLưu ý: từ giờ câu hỏi, hội thoại trước đó và điều khoản tìm được sẽ gửi tới địa chỉ trên."
    return "Đã chuyển sang: " + llm.describe() + note


def main(argv=None):
    p = argparse.ArgumentParser(description="Hỏi đáp luật lao động")
    p.add_argument("--llm", choices=("local", "api"), help="mặc định lấy LLM_MODE trong .env")
    p.add_argument("--model", help="mặc định lấy tên model trong .env")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    opened = []

    def keep(x):
        opened.append(x)
        return x

    try:
        llm = keep(SwitchableLlm(args.llm, args.model))
        graph = keep(GraphStore(load_neo4j_settings()))
        settings, qdrant = load_settings(), load_qdrant_settings()
        chunks = ChunkStore(keep(open_client(qdrant)), qdrant.collection, settings)
        if not chunks.exists():
            raise StoreError("chưa có dữ liệu Qdrant, hãy chạy python -m vectorstore.index")
        embedder = keep(create_embedder(settings))
        priority = Ontology().priority
        titles = {r["id"]: r["title"] for r in graph.query("MATCH (d:Document) RETURN d.id AS id, d.title AS title")}

        def retrieve(question):
            return rules(priority, titles) + format_local(
                local_context(question, embedder, chunks, graph, priority=priority))

        session = ChatSession(llm, retrieve)
        print(f"Đang dùng: {llm.describe()}\n{HELP}")
        while True:
            try:
                line = input("\nBạn: ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                return 0
            if line.lower() in ("/thoat", "/exit", "/quit"):
                return 0
            if line.startswith("/"):
                print(command(line, llm))
            elif line:
                try:
                    print("\nTrợ lý: " + session.ask(line))
                except KeyboardInterrupt:
                    print("\nĐã dừng câu này.")
                except ERRORS as exc:
                    print(f"LỖI: {exc}\nCó thể hỏi lại, hoặc đổi LLM bằng /local, /api.", file=sys.stderr)
    except ERRORS as exc:
        print(f"LỖI: {exc}", file=sys.stderr)
        return 1
    finally:
        for x in reversed(opened):
            x.close()


if __name__ == "__main__":
    sys.exit(main())
