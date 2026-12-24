"""Xem ngữ cảnh mà chat sẽ dùng: python -m retrieval "câu hỏi" [--global] [--ngay 2027-01-01]"""
import argparse
import logging
import sys
from datetime import date

from api_client import ApiError
from chat.understand import Query
from embedding import ConfigError
from graph.store import GraphStoreError
from vectorstore.store import StoreError

from .open import open_retriever


def main(argv=None):
    p = argparse.ArgumentParser(description="Lấy ngữ cảnh cho câu hỏi, không gọi LLM viết lại hay trả lời")
    p.add_argument("question")
    p.add_argument("--global", dest="is_global", action="store_true", help="câu hỏi tổng quan")
    p.add_argument("--ngay", type=date.fromisoformat, default=date.today(), help="ngày áp dụng, YYYY-MM-DD")
    p.add_argument("--chars", type=int, default=20000)
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    try:
        with open_retriever() as retriever:
            print(retriever(Query(args.question, args.question, args.ngay, "global" if args.is_global else "local"), args.chars))
        return 0
    except (ApiError, ConfigError, StoreError, GraphStoreError, OSError) as exc:
        print(f"LỖI: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
