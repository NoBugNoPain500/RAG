"""Hỏi đáp trong terminal: python -m chat [--llm local|api] [--model TÊN]"""
import argparse
import logging
import sys

from api_client import ApiError
from embedding import ConfigError
from graph.store import GraphStoreError
from llm import SwitchableLlm
from retrieval.open import open_retriever
from vectorstore.store import StoreError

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
    llm = None
    try:
        llm = SwitchableLlm(args.llm, args.model)
        with open_retriever(llm) as retriever:
            session = ChatSession(llm, retriever)
            print(f"Đang dùng: {llm.describe()}\n{HELP}")
            return talk(session, llm)
    except ERRORS as exc:
        print(f"LỖI: {exc}", file=sys.stderr)
        return 1
    finally:
        if llm:
            llm.close()


def talk(session, llm):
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


if __name__ == "__main__":
    sys.exit(main())
