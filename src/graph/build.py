"""Dựng graph từ output/chunks và lưu vào Neo4j: python -m graph.build

Bước 1 (tốn tiền LLM, có cache): trích xuất từng chunk độc lập.
Bước 2 (làm lại toàn bộ mỗi lần): hợp nhất tên, nối cạnh, chia community, thay graph cũ.
"""
import argparse
import logging
import sys

from api_client import ApiError
from embedding import ConfigError, EmbeddingError, create_embedder, load_settings
from embedding.config import ENV_FILE
from llm import LlmClient, load_llm_settings
from vectorstore.index import CHUNK_DIR, load_chunks
from vectorstore.store import StoreError

from . import community, resolve
from .extract import Extractor, clean
from .ontology import Ontology
from .references import ReferenceLinker
from .report import write_report
from .store import GraphStore, GraphStoreError, load_neo4j_settings, to_rows

WORK_DIR = ENV_FILE.parent / "output" / "graph"


def pick(leaves, limit):
    """Lấy rải đều, để lần chạy thử chạm tới mọi tài liệu lớn chứ không chỉ tài liệu đầu."""
    if not limit or limit >= len(leaves):
        return leaves
    return [leaves[i * len(leaves) // limit] for i in range(limit)]


def assemble(chunk_list, extractor, llm, vectors, ontology, work, concurrency, errors=(), log=print):
    """Bước 2, phần tính toán. Chỉ đọc cache trích xuất nên không phụ thuộc thứ tự chunk."""
    chunks = {c["chunk_id"]: c for c in chunk_list}
    leaves = [c for c in chunk_list if c["is_leaf"]]
    errors, dropped, extractions = list(errors), [], {}
    for c in leaves:
        output = extractor.load(c)
        if output is not None:
            entities, relations, bad = clean(output, c, ontology)
            extractions[c["chunk_id"]] = (entities, relations)
            dropped += bad

    groups = resolve.group_mentions(extractions, chunks, ontology)
    pairs = resolve.candidate_pairs(groups, vectors, ontology)
    decisions, bad = resolve.judge(pairs, groups, llm, work / "decisions.json", ontology, log, concurrency)
    errors += bad
    member, refused = resolve.cluster(groups, decisions, ontology)
    entities, by_key, type_conflicts = resolve.build_entities(groups, member, ontology)
    facts, bad, notes = resolve.build_facts(extractions, chunks, entities, by_key, ontology)
    dropped += bad
    edges = resolve.build_edges(facts)

    community.mark_hubs(entities, len(extractions), ontology)
    communities, bad = community.write_reports(
        community.detect(entities, edges, ontology), entities, facts, edges, chunks, llm,
        work / "community_reports.json", concurrency, log)
    errors += bad
    references, missing, ambiguous = ReferenceLinker(chunk_list, ontology).link()
    return {"chunks": chunks, "leaf_count": len(leaves), "extractions": extractions, "entities": entities,
            "facts": facts, "edges": edges, "communities": communities, "references": references,
            "missing": missing, "ambiguous": ambiguous, "dropped": dropped, "notes": notes, "refused": refused,
            "type_conflicts": type_conflicts, "value_conflicts": resolve.value_conflicts(facts), "errors": errors}


def community_text(c):
    return "\n".join([c["title"], c["summary"], *c["findings"]])


def save(store, data, vectors, embedding_model):
    texts = [community_text(c) for c in data["communities"]]
    nodes, edges = to_rows(data["chunks"], data["references"], data["missing"], data["entities"], data["facts"],
                           data["edges"], data["communities"], vectors.get(texts) if texts else [], embedding_model)
    store.replace(nodes, edges)
    return {k: len(v) for k, v in nodes.items()}


def main(argv=None):
    parser = argparse.ArgumentParser(description="Dựng graph tri thức từ các chunk")
    parser.add_argument("--dry-run", action="store_true", help="chỉ đếm việc cần làm, không gọi LLM, không ghi")
    parser.add_argument("--extract-only", action="store_true", help="chỉ trích xuất, chưa ghi Neo4j")
    parser.add_argument("--document", help="chỉ trích xuất tài liệu này")
    parser.add_argument("--limit", type=int, help="chỉ trích xuất N chunk, lấy rải đều các tài liệu")
    parser.add_argument("--allow-partial", action="store_true", help="vẫn ghi graph khi còn chunk chưa trích xuất")
    args = parser.parse_args(argv)
    if args.limit is not None and args.limit < 1:
        parser.error("--limit phải lớn hơn 0")
    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    logging.getLogger("httpx").setLevel(logging.ERROR)
    llm = embedder = store = None
    try:
        chunks = load_chunks(CHUNK_DIR)
        ontology = Ontology()
        settings = load_llm_settings(need_key=not args.dry_run)
        extractor = Extractor(WORK_DIR / "extractions", ontology, settings.model)
        leaves = [c for c in chunks if c["is_leaf"]]
        picked = [c for c in leaves if not args.document or c["file_metadata"]["document_id"] == args.document]
        picked = pick(picked, args.limit)
        if not picked:
            raise ConfigError("không có chunk nào khớp với --document hoặc --limit")
        if args.dry_run:
            todo = [c for c in picked if extractor.load(c) is None]
            words = sum(len(c["embed_text"].split()) + len(extractor.prompt.split()) for c in todo)
            print(f"LLM: {settings.model} tại {settings.base_url}\nCần trích xuất {len(todo)}/{len(picked)} chunk, "
                  f"gửi khoảng {words} từ (chưa tính câu trả lời, bước hợp nhất và báo cáo). Chưa gọi gì.")
            return 0
        if not args.extract_only:  # kiểm tra trước, để không tốn tiền LLM rồi mới biết không ghi được
            store = GraphStore(load_neo4j_settings())
            embedding = load_settings()
            embedder = create_embedder(embedding)
        llm = LlmClient(settings)
        errors = extractor.run(llm, picked, settings.concurrency)
        messages = [f"`{cid}`: {e}" for cid, e in errors.items()]
        if args.extract_only:
            print(f"Xem kết quả từng chunk trong {extractor.folder}")
            print("\n".join(messages), file=sys.stderr)
            return 1 if errors else 0
        lacking = sum(extractor.load(c) is None for c in leaves)
        if lacking and not args.allow_partial:
            raise ConfigError(f"còn {lacking}/{len(leaves)} chunk chưa trích xuất, chưa ghi graph để tránh thiếu "
                              "dữ liệu. Chạy lại, hoặc thêm --allow-partial" + "".join(f"\n  {m}" for m in messages[:5]))
        vectors = resolve.VectorCache(WORK_DIR / "vectors.npz", embedder, embedding)
        data = assemble(chunks, extractor, llm, vectors, ontology, WORK_DIR, settings.concurrency, messages)
        write_report(WORK_DIR / "report.md", data)
        counts = save(store, data, vectors, embedding.model)
        print("Đã ghi Neo4j: " + ", ".join(f"{n} {k}" for k, n in counts.items()))
        print(f"Báo cáo để kiểm tra: {WORK_DIR / 'report.md'}")
        if data["errors"]:
            print(f"Có {len(data['errors'])} lỗi LLM, xem đầu báo cáo rồi chạy lại.", file=sys.stderr)
        return 1 if data["errors"] else 0
    except (ApiError, ConfigError, EmbeddingError, StoreError, GraphStoreError, OSError, ValueError) as exc:
        print(f"LỖI: {exc}", file=sys.stderr)
        return 1
    finally:
        for x in (llm, embedder, store):
            if x:
                x.close()


if __name__ == "__main__":
    sys.exit(main())
