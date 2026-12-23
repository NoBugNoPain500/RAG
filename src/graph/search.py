"""Lấy ngữ cảnh cho câu hỏi, kết hợp Qdrant và Neo4j: python -m graph.search "câu hỏi"

local:  câu hỏi về quy định cụ thể. Qdrant tìm chunk gốc, graph mở rộng ra điều khoản liên quan.
global: câu hỏi tổng quan. Tìm trong báo cáo community.
"""
import argparse
import logging
import sys

from api_client import ApiError
from embedding import ConfigError, create_embedder, load_settings
from vectorstore.store import ChunkStore, StoreError, load_qdrant_settings, open_client

from .ontology import Ontology, normalize
from .resolve import value_key
from .store import GraphStore, GraphStoreError, load_neo4j_settings

REFERENCES = """
MATCH (c:Chunk) WHERE c.id IN $ids
MATCH (c)-[r:REFERS_TO]->(t:Chunk)
RETURN c.id AS source, r.text AS text, t.id AS id, t.citation AS citation, t.text AS content"""
MISSING = """
MATCH (c:Chunk)-[:REFERS_TO]->(m:MissingRef) WHERE c.id IN $ids
WITH DISTINCT m
OPTIONAL MATCH (o:Chunk)-[:REFERS_TO]->(m) WHERE NOT o.id IN $ids
WITH m, o ORDER BY o.id
RETURN m.id AS id, m.label AS label, m.document AS document, m.document_name AS name, m.reason AS reason,
       m.fallback AS fallback, collect(o {.id, .citation, .text})[..2] AS others
ORDER BY id"""
# Mọi điều các nguồn ưu tiên nói về cùng một quan hệ với những fact đã tìm được.
PREFERRED = """
MATCH (f:Fact)-[:SUBJECT]->(a:Entity), (f)-[:OBJECT]->(b:Entity) WHERE f.id IN $ids
MATCH (a)<-[:SUBJECT]-(g:Fact)-[:OBJECT]->(b), (g)-[:STATED_IN]->(c:Chunk)
WHERE g.type = f.type AND c.document_id IN $documents AND NOT g.id IN $ids AND g.value <> ''
RETURN DISTINCT g.id AS id, a.name AS source, g.type AS type, b.name AS target, g.value AS value,
       g.condition AS condition, g.description AS description, c.id AS chunk_id, c.citation AS citation,
       c.text AS content, c.document_id AS document_id
ORDER BY id"""
# Thực thể có trong chunk tìm được, hoặc được gọi tên ngay trong câu hỏi. Không đi qua hub.
FACTS = """
MATCH (e:Entity)
WHERE (NOT e.is_hub AND EXISTS { MATCH (e)<-[:MENTIONS]-(c:Chunk) WHERE c.id IN $ids })
   OR any(k IN e.alias_keys WHERE $question CONTAINS (' ' + k + ' '))
WITH collect(e) AS found
UNWIND found AS e
MATCH (e)<-[:SUBJECT|OBJECT]-(f:Fact)
WITH DISTINCT f, found
MATCH (f)-[:SUBJECT]->(a:Entity), (f)-[:OBJECT]->(b:Entity), (f)-[:STATED_IN]->(c:Chunk)
WITH f, a, b, c,
     size([x IN [a, b] WHERE x IN found AND any(k IN x.alias_keys WHERE $question CONTAINS (' ' + k + ' '))]) AS named,
     size([x IN [a, b] WHERE x IN found AND NOT x.is_hub]) AS near
WHERE near > 0 OR named = 2
RETURN f.id AS id, a.name AS source, f.type AS type, b.name AS target, f.value AS value,
       f.condition AS condition, f.description AS description, c.id AS chunk_id, c.citation AS citation,
       c.text AS content, c.document_id AS document_id,
       named * 2 + near + CASE WHEN c.id IN $ids THEN 2 ELSE 0 END AS score
ORDER BY score DESC, f.id LIMIT $limit"""
COMMUNITIES = """
MATCH (c:Community) WHERE c.embedding_model = $model AND size(c.embedding) = size($vector)
RETURN c.title AS title, c.summary AS summary, c.findings AS findings, c.level AS level,
       vector.similarity.cosine(c.embedding, $vector) AS score
ORDER BY score DESC, c.id LIMIT $limit"""


def apply_priority(rows, priority):
    """Đánh dấu fact có giá trị khác với nguồn được ưu tiên hơn. Không bỏ fact nào."""
    rank = {d: i for i, d in enumerate(priority)}
    groups = {}
    for r in rows:
        r["better"] = []
        if r["value"]:
            groups.setdefault((r["source"], r["type"], r["target"]), []).append(r)
    for group in groups.values():
        for r in group:
            mine = rank.get(r["document_id"], len(rank))
            better = [g for g in group if rank.get(g["document_id"], len(rank)) < mine]
            # Nguồn ưu tiên cũng nêu giá trị này (kèm giá trị khác cho điều kiện khác) thì không phải mâu thuẫn.
            if better and value_key(r["value"]) not in {value_key(g["value"]) for g in better}:
                r["better"] = better
    return rows


def local_context(question, embedder, chunk_store, graph, limit=5, extra=4, facts=15, priority=()):
    vector = embedder.embed_query(question)
    hits = chunk_store.search(question, vector, limit)
    ids = [c["chunk_id"] for _, c in hits]
    chunks = [{"id": c["chunk_id"], "citation": c["citation"], "text": c["embed_text"], "why": "khớp câu hỏi"}
              for _, c in hits]
    known = {r["id"] for r in graph.query("MATCH (c:Chunk) WHERE c.id IN $ids RETURN c.id AS id", ids=ids)}
    seen = set(ids)

    def add(cid, citation, text, why):
        # Chunk đã nằm trong một chunk được chọn, hoặc ngược lại, thì không lặp lại.
        if cid not in seen and not any(s.startswith(cid + "__") or cid.startswith(s + "__") for s in seen):
            seen.add(cid)
            chunks.append({"id": cid, "citation": citation, "text": text, "why": why})

    order = {i: n for n, i in enumerate(ids)}
    references = sorted(graph.query(REFERENCES, ids=ids), key=lambda r: (order[r["source"]], r["id"]))
    for r in references[:extra]:
        add(r["id"], r["citation"], r["content"], f"được dẫn chiếu: {r['text']}")
    rows = graph.query(FACTS, ids=ids, question=f" {normalize(question)} ", limit=facts)
    if priority and rows:
        rows += graph.query(PREFERRED, ids=[r["id"] for r in rows], documents=list(priority))
    apply_priority(rows, priority)
    for r in [b for r in rows for b in r["better"]][:extra]:
        add(r["chunk_id"], r["citation"], r["content"], "nguồn được ưu tiên, ghi giá trị khác")

    # Điều khoản bị thiếu: tìm nội dung thay thế đang có, và nói rõ đó không phải nguyên văn.
    missing = graph.query(MISSING, ids=ids)
    for other in [o for m in missing for o in m["others"]][:2]:
        add(other["id"], other["citation"], other["text"], "cũng nhắc tới điều khoản đang thiếu")
    for document in list(dict.fromkeys(m["fallback"] for m in missing if m["fallback"]))[:2]:
        for _, c in chunk_store.search(question, vector, 1, document):
            add(c["chunk_id"], c["citation"], c["embed_text"], "gần nghĩa, thay cho điều khoản đang thiếu")

    room = len(chunks) + extra
    for r in rows:
        if len(chunks) >= room:
            break
        add(r["chunk_id"], r["citation"], r["content"], f"cùng nói về: {r['source']}, {r['target']}")
    return {"chunks": chunks, "facts": rows, "missing": missing,
            "stale": [i for i in ids if i not in known]}


def global_context(question, embedder, graph, limit=5):
    vector = [float(x) for x in embedder.embed_query(question)]
    return graph.query(COMMUNITIES, vector=vector, model=embedder.settings.model, limit=limit)


def rules(priority, titles):
    """Quy tắc đi kèm ngữ cảnh, để LLM trả lời xử lý đúng chỗ khác nhau và chỗ thiếu."""
    out = ["## Quy tắc khi trả lời"]
    if priority:
        names = " > ".join(titles.get(d, d) for d in priority)
        out.append(f"- Các nguồn ghi khác nhau trong cùng điều kiện: trả lời theo {names} trước các nguồn khác, "
                   "và nêu thêm giá trị ở nguồn còn lại.")
    out.append("- Điều khoản ghi là còn thiếu: nói rõ chưa có dữ liệu, không tự đoán nội dung.")
    return "\n".join(out) + "\n\n"


def format_local(context):
    """Đoạn chữ sẵn sàng đưa vào prompt trả lời."""
    out = ["## Điều khoản"]
    for n, c in enumerate(context["chunks"], 1):
        out.append(f"\n[{n}] {c['citation']} ({c['why']})\n{c['text']}")
    out.append("\n## Quan hệ")
    for f in context["facts"]:
        extra = "".join(f"; {k}: {f[v]}" for k, v in (("giá trị", "value"), ("điều kiện", "condition")) if f[v])
        out.append(f"- {f['description'] or f['source'] + ' ' + f['type'] + ' ' + f['target']}{extra} [{f['citation']}]")
        if f["better"]:
            values = "; ".join(dict.fromkeys(
                b["value"] + (f" khi {b['condition']}" if b["condition"] else "") for b in f["better"]))
            out.append(f"  (nguồn được ưu tiên ghi khác: {values})")
    if context["missing"]:
        out.append("\n## Được dẫn chiếu nhưng chưa có trong dữ liệu")
        out += [f"- {m['label']}, {m['name'] or 'văn bản'} ({m['document']}): {m['reason']}" for m in context["missing"]]
    return "\n".join(out)


def format_global(rows):
    return "\n\n".join(f"## {r['title']}\n{r['summary']}\n" + "\n".join(f"- {f}" for f in r["findings"]) for r in rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Lấy ngữ cảnh từ Qdrant và Neo4j")
    parser.add_argument("question")
    parser.add_argument("--global", dest="is_global", action="store_true", help="câu hỏi tổng quan")
    parser.add_argument("--limit", type=int, default=5)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    embedder = graph = client = None
    try:
        settings = load_settings()
        graph = GraphStore(load_neo4j_settings())
        priority = Ontology().priority
        titles = {r["id"]: r["title"] for r in graph.query("MATCH (d:Document) RETURN d.id AS id, d.title AS title")}
        embedder = create_embedder(settings)
        if args.is_global:
            rows = global_context(args.question, embedder, graph, args.limit)
            print(rows and rules(priority, titles) + format_global(rows) or "Chưa có community nào cho model embedding này, hãy chạy python -m graph.build")
            return 0
        qdrant = load_qdrant_settings()
        client = open_client(qdrant)
        chunk_store = ChunkStore(client, qdrant.collection, settings)
        if not chunk_store.exists():
            raise StoreError("chưa có dữ liệu Qdrant, hãy chạy python -m vectorstore.index")
        context = local_context(args.question, embedder, chunk_store, graph, args.limit, priority=priority)
        print(rules(priority, titles) + format_local(context))
        if context["stale"]:
            print(f"CẢNH BÁO: Qdrant có chunk mà Neo4j không có: {', '.join(context['stale'])}. "
                  "Hãy chạy lại graph.build và vectorstore.index.", file=sys.stderr)
        return 0
    except (ApiError, ConfigError, StoreError, GraphStoreError, OSError) as exc:
        print(f"LỖI: {exc}", file=sys.stderr)
        return 1
    finally:
        for x in (embedder, graph, client):
            if x:
                x.close()


if __name__ == "__main__":
    sys.exit(main())
