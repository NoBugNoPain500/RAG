"""Tìm thử để kiểm tra chất lượng: python -m vectorstore.search "câu hỏi" """
import argparse
import logging
import sys

from embedding import ConfigError, EmbeddingError, create_embedder, load_settings

from .store import ChunkStore, StoreError, load_qdrant_settings, open_client


def main(argv=None):
    parser = argparse.ArgumentParser(description="Tìm chunk trong Qdrant")
    parser.add_argument("question")
    parser.add_argument("--limit", type=int, default=5)
    parser.add_argument("--document", help="chỉ tìm trong document_id này")
    parser.add_argument("--mode", choices=("hybrid", "dense", "sparse"), default="hybrid",
                        help="dense: theo nghĩa; sparse: theo từ khóa; hybrid: cả hai")
    parser.add_argument("--full", action="store_true", help="in toàn bộ nội dung chunk")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    client = embedder = None
    try:
        settings, qdrant = load_settings(), load_qdrant_settings()
        client = open_client(qdrant)
        store = ChunkStore(client, qdrant.collection, settings)
        if not store.exists():
            raise StoreError(f"chưa có collection {store.collection}, hãy chạy python -m vectorstore.index")
        embedder = create_embedder(settings)
        hits = store.search(args.question, embedder.embed_query(args.question),
                            args.limit, args.document, args.mode)
        for n, (score, c) in enumerate(hits, 1):
            text = c["text"] if args.full else " ".join(c["text"].split())[:220]
            print(f"\n{n}. [{score:.3f}] {c['citation']}\n   {c['chunk_id']}\n   {text}")
        if not hits:
            print("Không tìm thấy chunk nào.")
        return 0
    except (ConfigError, EmbeddingError, StoreError, OSError) as exc:
        print(f"LỖI: {exc}", file=sys.stderr)
        return 1
    finally:
        if embedder:
            embedder.close()
        if client:
            client.close()


if __name__ == "__main__":
    sys.exit(main())
