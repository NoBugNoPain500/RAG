"""Đọc CSV do graph.export_csv tạo, dựng graph và ghi vào Neo4j. Không gọi LLM.

    python -m graph.build_from_csv --check    # kiểm tra và viết báo cáo, chưa ghi Neo4j
    python -m graph.build_from_csv            # thay graph trong Neo4j
"""
import argparse
import sys
from pathlib import Path

from api_client import ApiError
from embedding import ConfigError, create_embedder, load_settings
from vectorstore.index import CHUNK_DIR, load_chunks
from vectorstore.store import StoreError

from . import build, community, resolve
from .extract import clean
from .ontology import Ontology
from .references import ReferenceLinker
from .report import write_report
from .store import GraphStore, GraphStoreError, load_neo4j_settings
from .tables import CSV_DIR, TableError, fingerprint, read_extractions, read_table


def usable_chunks(folder, leaves):
    """(các chunk_id dùng được, {chunk_id: lý do không dùng được})."""
    rows, good, bad = {r["chunk_id"]: r for r in read_table(folder, "chunks")}, set(), {}
    for c in leaves:
        row = rows.get(c["chunk_id"])
        if row is None:
            bad[c["chunk_id"]] = "không có trong CSV"
        elif row["status"] != "ok":
            bad[c["chunk_id"]] = f"chưa trích xuất được ({row['status']}) {row['error']}".strip()
        elif row["text_sha256"] != fingerprint(c):
            bad[c["chunk_id"]] = "nội dung chunk đã đổi sau khi xuất CSV"
        else:
            good.add(c["chunk_id"])
    return good, bad


def read_decisions(folder, groups):
    decisions, unanswered = {}, 0
    for r in read_table(folder, "name_pairs"):
        same = r["same"].strip().lower()
        if same not in ("yes", "no", ""):
            raise TableError(f"name_pairs.csv: cột same phải là yes, no hoặc trống, không phải {r['same']!r}")
        a, b = sorted((r["name_a"], r["name_b"]))
        if not same:
            unanswered += 1
        elif a in groups and b in groups and a != b:
            decisions[a, b] = same == "yes"
    return decisions, unanswered


def read_communities(folder, entities, chunks):
    """Bỏ cụm có thành viên không còn tồn tại (do bạn sửa CSV hoặc ontology.yaml sau khi xuất)."""
    done, stale, empty = [], 0, 0
    for r in read_table(folder, "communities"):
        if not r["title"]:
            empty += 1
        elif not set(r["member_ids"]) <= set(entities):
            stale += 1
        else:
            done.append({"id": r["community_id"], "level": int(r["level"]), "parent_id": r["parent_id"] or None,
                         "members": r["member_ids"], "title": r["title"], "summary": r["summary"],
                         "findings": r["findings"], "chunk_ids": [c for c in r["chunk_ids"] if c in chunks]})
    known = {c["id"] for c in done}
    for c in done:
        if c["parent_id"] not in known:
            c["parent_id"] = None
    return done, stale, empty


def assemble(chunk_list, folder, ontology, allow_partial=False):
    """Cùng các bước với graph.build.assemble, nhưng lấy câu trả lời của LLM từ CSV."""
    chunks = {c["chunk_id"]: c for c in chunk_list}
    leaves = [c for c in chunk_list if c["is_leaf"]]
    good, bad = usable_chunks(folder, leaves)
    if not good:
        raise TableError("không có chunk nào dùng được trong CSV")
    if bad and not allow_partial:
        some = "".join(f"\n  {cid}: {why}" for cid, why in list(bad.items())[:5])
        raise TableError(f"{len(bad)}/{len(leaves)} chunk chưa dùng được, chưa dựng graph để tránh thiếu dữ liệu. "
                         f"Chạy nốt graph.export_csv, hoặc thêm --allow-partial{some}")
    outputs, extractions, dropped = read_extractions(folder), {}, []
    for cid in sorted(good):
        entities, relations, lost = clean(outputs.get(cid, {}), chunks[cid], ontology)
        extractions[cid] = (entities, relations)
        dropped += lost

    groups = resolve.group_mentions(extractions, chunks, ontology)
    decisions, unanswered = read_decisions(folder, groups)
    member, refused = resolve.cluster(groups, decisions, ontology)
    entities, by_key, type_conflicts = resolve.build_entities(groups, member, ontology)
    facts, lost, notes = resolve.build_facts(extractions, chunks, entities, by_key, ontology)
    dropped += lost
    edges = resolve.build_edges(facts)
    community.mark_hubs(entities, len(extractions), ontology)
    communities, stale, empty = read_communities(folder, entities, chunks)
    references, missing, ambiguous = ReferenceLinker(chunk_list, ontology).link()

    errors = [f"`{cid}`: {why}" for cid, why in bad.items()]
    if unanswered:
        errors.append(f"{unanswered} cặp tên chưa có câu trả lời, tạm coi là khác nhau")
    if empty:
        errors.append(f"{empty} cụm chưa có báo cáo, đã bỏ qua")
    if stale:
        errors.append(f"{stale} cụm không còn khớp vì CSV hoặc ontology.yaml đã đổi, đã bỏ qua")
    return {"chunks": chunks, "leaf_count": len(leaves), "extractions": extractions, "entities": entities,
            "facts": facts, "edges": edges, "communities": communities, "references": references,
            "missing": missing, "ambiguous": ambiguous, "dropped": dropped, "notes": notes, "refused": refused,
            "type_conflicts": type_conflicts, "value_conflicts": resolve.value_conflicts(facts), "errors": errors}


def main(argv=None):
    p = argparse.ArgumentParser(description="Dựng graph từ CSV")
    p.add_argument("--csv", type=Path, default=CSV_DIR)
    p.add_argument("--chunks", type=Path, default=CHUNK_DIR)
    p.add_argument("--check", action="store_true", help="chỉ kiểm tra và viết báo cáo, không ghi Neo4j")
    p.add_argument("--allow-partial", action="store_true", help="vẫn dựng khi còn chunk chưa trích xuất")
    args = p.parse_args(argv)
    store = embedder = None
    try:
        data = assemble(load_chunks(args.chunks), args.csv, Ontology(), args.allow_partial)
        report = args.csv.parent / "report.md"
        write_report(report, data)
        print(f"{len(data['entities'])} thực thể, {len(data['facts'])} fact, {len(data['edges'])} cạnh, "
              f"{len(data['communities'])} cụm. Báo cáo: {report}")
        for e in data["errors"][:10]:
            print(f"  lưu ý: {e}", file=sys.stderr)
        if args.check:
            return 0
        store = GraphStore(load_neo4j_settings())
        # Vector của cụm phải cùng model với vector câu hỏi lúc tìm kiếm, nên tạo ở đây, không lấy từ CSV.
        settings = load_settings()
        embedder = create_embedder(settings)
        vectors = resolve.VectorCache(args.csv.parent / "build_vectors.npz", embedder, settings)
        counts = build.save(store, data, vectors, settings.model)
        print("Đã ghi Neo4j: " + ", ".join(f"{n} {k}" for k, n in counts.items()))
        return 0
    except (ApiError, ConfigError, StoreError, GraphStoreError, OSError, ValueError) as exc:
        print(f"LỖI: {exc}", file=sys.stderr)
        return 1
    finally:
        for x in (store, embedder):
            if x:
                x.close()


if __name__ == "__main__":
    sys.exit(main())
