"""Mở Qdrant, Neo4j và các model theo .env."""
from contextlib import contextmanager

from embedding import create_embedder, load_settings
from graph.store import GraphStore, load_neo4j_settings
from vectorstore.store import ChunkStore, StoreError, load_qdrant_settings, open_client

from .pipeline import Retriever
from .rerank import create_reranker, load_rerank_mode


@contextmanager
def open_retriever(llm=None):
    """llm chỉ cần khi RERANK=llm."""
    mode, opened = load_rerank_mode(), []

    def keep(x):
        opened.append(x)
        return x

    try:
        graph = keep(GraphStore(load_neo4j_settings()))
        settings, qdrant = load_settings(), load_qdrant_settings()
        client = keep(open_client(qdrant))
        chunks = ChunkStore(client, qdrant.collection, settings)
        if not chunks.exists():
            raise StoreError("chưa có dữ liệu Qdrant, hãy chạy python -m vectorstore.index")
        embedder = keep(create_embedder(settings))
        reranker = create_reranker(mode, client, qdrant.collection, llm, "cuda" if settings.mode == "cuda" else "cpu")
        yield Retriever(embedder, chunks, graph, reranker)
    finally:
        for x in reversed(opened):
            x.close()
