"""Dùng LLM đọc chunk và xuất CSV, chưa ghi Neo4j: python -m graph.export_csv

Không có --urls: dùng LLM cấu hình trong .env (api hoặc local).
Có --urls: dùng LLM trên máy, một hoặc nhiều server, ví dụ --urls http://localhost:11434/v1 --model qwen3:14b
"""
import argparse
import json
import sys
from pathlib import Path

from api_client import ApiError
from embedding import ConfigError, create_embedder, load_settings
from llm import LlmClient, LocalLlm, load_llm_settings
from vectorstore.index import CHUNK_DIR, load_chunks
from vectorstore.store import StoreError

from . import build, community, resolve
from .extract import Extractor
from .ontology import Ontology
from .tables import CSV_DIR, extraction_rows, fingerprint, write_table


def write_extractions(folder, leaves, extractor, ontology, errors):
    # Hai bảng sau phụ thuộc bảng này. Xóa bản cũ để không ai ghép nhầm hai lần chạy.
    for name in ("name_pairs", "communities"):
        (folder / f"{name}.csv").unlink(missing_ok=True)
    chunks, entities, relations = [], [], []
    for c in leaves:
        output, cid = extractor.load(c), c["chunk_id"]
        status = "ok" if output is not None else "error" if cid in errors else "pending"
        es, rs = extraction_rows(output, c, ontology) if output is not None else ([], [])
        entities += es
        relations += rs
        chunks.append({"chunk_id": cid, "document_id": c["file_metadata"]["document_id"], "citation": c["citation"],
                       "text_sha256": fingerprint(c), "model": extractor.model, "status": status,
                       "error": errors.get(cid, "") if status == "error" else "",
                       "entity_count": len(es), "relation_count": len(rs)})
    write_table(folder, "chunks", chunks)
    write_table(folder, "entities", entities)
    write_table(folder, "relations", relations)
    return chunks, entities, relations


def write_merges(folder, data, vectors, ontology, model, decisions_file):
    """Quyết định gộp tên và báo cáo cụm, đủ để dựng lại đúng graph này mà không cần LLM."""
    groups = resolve.group_mentions(data["extractions"], data["chunks"], ontology)
    cache, pairs = resolve.load_json(decisions_file), []
    for a, b in resolve.candidate_pairs(groups, vectors, ontology):
        answer = cache.get(resolve.digest(model, resolve.JUDGE_PROMPT, a, b))
        pairs.append({"name_a": a, "name_b": b, "same": "" if answer is None else "yes" if answer["same"] else "no",
                      "reason": answer["reason"] if answer else "LLM chưa trả lời"})
    done, rows = {c["id"]: c for c in data["communities"]}, []
    for c in community.detect(data["entities"], data["edges"], ontology):
        report = done.get(c["id"], {"title": "", "summary": "", "findings": [], "chunk_ids": []})
        rows.append({"community_id": c["id"], "level": c["level"], "parent_id": c["parent_id"] or "",
                     **{k: report[k] for k in ("title", "summary", "findings", "chunk_ids")},
                     "member_ids": c["members"], "member_names": [data["entities"][m]["name"] for m in c["members"]]})
    write_table(folder, "name_pairs", pairs)
    write_table(folder, "communities", rows)  # ghi sau cùng: có file này nghĩa là đã xuất đủ
    return pairs, rows


def export(chunks, llm, embedder, out, limit=None, ontology=None, log=print):
    """Trả về danh sách lỗi. CSV nằm trong out/csv, cache để chạy tiếp nằm trong out/cache."""
    ontology, cache, folder = ontology or Ontology(), out / "cache", out / "csv"
    leaves = [c for c in chunks if c["is_leaf"]]
    picked = build.pick(leaves, limit)
    extractor = Extractor(cache / "extractions", ontology, llm.model)
    workers = llm.settings.concurrency
    errors = {}
    try:
        errors = extractor.run(llm, picked, workers, log)
        if errors:  # nhiệt độ 0 hỏi lại sẽ hỏng y như cũ, nên lần hai phải khác đi một chút
            log(f"Thử lại {len(errors)} chunk lỗi")
            llm.temperature = 0.3  # chỉ LocalLlm dùng; với API thì theo LLM_TEMPERATURE
            errors = extractor.run(llm, [c for c in picked if c["chunk_id"] in errors], workers, log)
    finally:  # kể cả khi server chết giữa chừng, phần đã xong vẫn ra được CSV
        llm.temperature = 0.0
        rows, entities, relations = write_extractions(folder, leaves, extractor, ontology, errors)
    log(f"Đã ghi {len(entities)} thực thể ({sum(bool(e['issue']) for e in entities)} bị loại), "
        f"{len(relations)} quan hệ ({sum(bool(r['issue']) for r in relations)} bị loại)")

    vectors = resolve.VectorCache(cache / "vectors.npz", embedder, embedder.settings)
    messages = [f"{cid}: {e}" for cid, e in errors.items()]
    data = build.assemble(chunks, extractor, llm, vectors, ontology, cache, workers, messages, log)
    pairs, communities = write_merges(folder, data, vectors, ontology, llm.model, cache / "decisions.json")
    pending = sum(r["status"] == "pending" for r in rows)
    log(f"Đã ghi {len(pairs)} cặp tên, {len(communities)} cụm vào {folder}"
        + (f". Còn {pending} chunk chưa làm" if pending else ""))
    return data["errors"]


def main(argv=None):
    p = argparse.ArgumentParser(description="Trích xuất graph bằng LLM, xuất CSV")
    p.add_argument("--chunks", type=Path, default=CHUNK_DIR)
    p.add_argument("--out", type=Path, default=CSV_DIR.parent)
    p.add_argument("--urls", help="các server LLM trên máy, cách nhau bằng dấu phẩy; bỏ trống thì theo .env")
    p.add_argument("--model", help="tên model, bắt buộc khi có --urls")
    p.add_argument("--parallel", type=int, default=2, help="số chunk cùng lúc trên MỖI server")
    p.add_argument("--timeout", type=float, default=600)
    p.add_argument("--context", type=int, default=16384, help="phải khớp với cấu hình của server")
    p.add_argument("--max-tokens", type=int, default=4096)
    p.add_argument("--extra", type=json.loads, default={"reasoning_effort": "none"},
                   help="JSON thêm vào mỗi request; mặc định tắt thinking trên Ollama")
    p.add_argument("--limit", type=int, help="chỉ thử N chunk, lấy rải đều các tài liệu")
    args = p.parse_args(argv)
    if min(args.parallel, args.max_tokens) < 1 or (args.limit is not None and args.limit < 1):
        p.error("--parallel, --max-tokens, --limit phải lớn hơn 0")
    urls = [u.strip() for u in (args.urls or "").split(",") if u.strip()]
    if bool(urls) != bool(args.model):
        p.error("--urls và --model phải đi cùng nhau")
    llm = embedder = None
    try:
        chunks = load_chunks(args.chunks)
        embedder = create_embedder(load_settings())  # nạp trước, lỗi thì biết ngay
        if urls:
            llm = LocalLlm(urls, args.model, args.parallel, args.timeout, args.context, args.max_tokens, args.extra)
            llm.check()
        else:
            llm = LlmClient(load_llm_settings())
        errors = export(chunks, llm, embedder, args.out, args.limit)
        for e in errors[:20]:
            print(f"  lỗi: {e}", file=sys.stderr)
        if errors:
            print(f"Có {len(errors)} lỗi. Chạy lại lệnh này để làm nốt.", file=sys.stderr)
        return 1 if errors else 0
    except (ApiError, ConfigError, StoreError, OSError, ValueError) as exc:
        print(f"LỖI: {exc}", file=sys.stderr)
        return 1
    finally:
        for x in (llm, embedder):
            if x:
                x.close()


if __name__ == "__main__":
    sys.exit(main())
