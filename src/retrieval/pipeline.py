"""Từ câu hỏi đã phân tích tới ngữ cảnh cho LLM.

câu gốc + câu viết lại ─► Qdrant ─► gộp RRF ─► thêm chunk từ Neo4j ─► rerank ─► chọn ─► ghép theo ngân sách
"""
from graph.search import MISSING, global_context

from .context import assemble
from .validity import Validity

POOL = 20          # số chunk lấy cho mỗi cách hỏi
SEEDS = 5          # số chunk đầu dùng để đi tiếp trong graph
GRAPH_EXTRA = 20   # số chunk lá tối đa thêm từ graph
KEEP = 8           # số chunk đưa vào ngữ cảnh
KEEP_TOP = 2       # số chunk đầu của RRF luôn được giữ
PER_SUB = 2        # số chunk tối thiểu cho mỗi ý
MAX_INVALID = 3    # số chunk tối đa của văn bản không còn hoặc chưa có hiệu lực
RRF_K = 60

RELATED = """
UNWIND range(0, size($ids) - 1) AS n
MATCH (c:Chunk {id: $ids[n]})-[:REFERS_TO]->(t:Chunk)
RETURN t.id AS id, 0 AS kind, n AS rank
UNION
UNWIND range(0, size($ids) - 1) AS n
MATCH (c:Chunk {id: $ids[n]})<-[:STATED_IN]-(:Fact)-[:SUBJECT|OBJECT]->(e:Entity)
WHERE NOT e.is_hub
WITH e, min(n) AS rank
MATCH (e)<-[:SUBJECT|OBJECT]-(:Fact)-[:STATED_IN]->(t:Chunk)
WHERE NOT t.id IN $ids
WITH t, min(rank) AS rank, count(DISTINCT e) AS shared
RETURN t.id AS id, 1 AS kind, rank - shared AS rank"""
FACTS = """
MATCH (c:Chunk)<-[:STATED_IN]-(f:Fact) WHERE c.id IN $ids
MATCH (f)-[:SUBJECT]->(a:Entity), (f)-[:OBJECT]->(b:Entity)
RETURN f.id AS id, a.name AS source, f.type AS type, b.name AS target, f.value AS value, f.condition AS condition,
       f.description AS description, c.id AS chunk_id, c.citation AS citation, c.document_id AS document_id
ORDER BY id"""
# Nguồn khác nói về cùng một quan hệ nhưng ghi giá trị khác.
OTHER_VALUES = """
MATCH (f:Fact)-[:SUBJECT]->(a:Entity), (f)-[:OBJECT]->(b:Entity), (f)-[:STATED_IN]->(c:Chunk)
WHERE f.id IN $ids AND f.value <> ''
MATCH (a)<-[:SUBJECT]-(g:Fact)-[:OBJECT]->(b), (g)-[:STATED_IN]->(d:Chunk)
WHERE g.type = f.type AND g.value <> '' AND g.value <> f.value
  AND (c.document_id IN $company) <> (d.document_id IN $company)
RETURN DISTINCT f.id AS fact, g.value AS value, g.condition AS condition, d.citation AS citation,
       d.document_id AS document_id
ORDER BY fact, citation"""


def rrf(lists):
    scores = {}
    for ids in lists:
        for n, i in enumerate(ids, 1):
            scores[i] = scores.get(i, 0) + 1 / (RRF_K + n)
    return sorted(scores, key=lambda i: -scores[i])


class Retriever:
    def __init__(self, embedder, chunks, graph, reranker=None):
        self.embedder, self.chunks, self.graph, self.reranker = embedder, chunks, graph, reranker
        documents = chunks.documents()
        self.validity = Validity(documents)
        self.company = sorted(d for d, m in documents.items() if m.get("source_type") != "legal_doc")
        self.scopes = {"any": None, "company": self.company, "law": sorted(set(documents) - set(self.company))}

    def __call__(self, query, budget):
        chunks = self.select(query)
        ids = [c["chunk_id"] for c in chunks]
        communities = global_context(query.question, self.embedder, self.graph, 4) if query.route == "global" else []
        return assemble(chunks, self.facts(chunks, query.as_of), self.graph.query(MISSING, ids=ids), communities,
                        lambda d: self.validity.note(d, query.as_of), query.as_of, budget)

    # --- tìm ứng viên

    def _find(self, seen, text, limit, documents=None):
        """Thêm chunk tìm được vào seen, trả về danh sách ID theo thứ hạng."""
        if documents == []:
            return []
        hits = self.chunks.search(text, self.embedder.embed_query(text), limit, documents)
        for _, c in hits:
            seen.setdefault(c["chunk_id"], c)
        return [c["chunk_id"] for _, c in hits]

    def select(self, query):
        """Các chunk đưa vào ngữ cảnh: văn bản còn hiệu lực trước, trong mỗi nhóm thì liên quan nhất trước."""
        seen, asked = {}, list(dict.fromkeys([query.original, query.question]))
        lists = [self._find(seen, t, POOL) for t in asked]
        if query.scope != "any":  # ưu tiên đúng nhóm văn bản, nhưng không chặn nhóm còn lại
            lists.append(self._find(seen, query.question, POOL, self.scopes[query.scope]))
        subs = [(text, self._find(seen, text, POOL // 2, self.scopes[scope])) for text, scope in query.subs]
        fused = rrf(lists + [ids for _, ids in subs])

        def valid(i):
            return not self.validity.note(seen[i]["document_id"], query.as_of)

        # Luật cũ hay lấn luật mới: chủ động tìm trong văn bản thay thế.
        extra = []
        old = dict.fromkeys(seen[i]["document_id"] for i in fused[:KEEP] if not valid(i))
        for new in dict.fromkeys(self.validity.successor[d] for d in old if d in self.validity.successor):
            extra += self._find(seen, query.question, 3, new)
        extra += self._from_graph(seen, query, fused[:SEEDS])
        pool = list(dict.fromkeys(fused + extra))

        ranked = self._order(asked, [seen[i] for i in pool])
        must = [i for i in fused if valid(i)][:KEEP_TOP]
        for text, ids in subs:
            # Rerank bằng LLM chỉ gọi một lần cho cả câu, không gọi thêm cho từng ý.
            best = self._order([text], [seen[i] for i in ids]) if getattr(self.reranker, "cheap", False) else ids
            must += [i for i in best if valid(i)][:PER_SUB]
        must = list(dict.fromkeys(must))
        picked, invalid = set(must), 0
        for i in ranked:
            if len(picked) >= max(KEEP, len(must)):
                break
            if i not in picked and not valid(i):
                if invalid >= MAX_INVALID:
                    continue
                invalid += 1
            picked.add(i)
        return [seen[i] for i in sorted((i for i in ranked if i in picked), key=lambda i: not valid(i))]

    def _order(self, texts, chunks):
        if self.reranker and chunks:
            chunks = self.reranker.order(texts, chunks)
        return [c["chunk_id"] for c in chunks]

    def _from_graph(self, seen, query, seeds):
        if not seeds:
            return []
        rows = sorted(self.graph.query(RELATED, ids=seeds), key=lambda r: (r["kind"], r["rank"], r["id"]))
        wanted = list(dict.fromkeys(r["id"] for r in rows if r["id"] not in seen))[:GRAPH_EXTRA]
        found = self.chunks.get_many(wanted)
        # Dẫn chiếu tới cả điều thì lấy từng khoản, để chấm riêng và không lặp nội dung cha con.
        leaves, queue = [], [found[i] for i in wanted if i in found]
        while queue:
            children = [i for c in queue if not c["is_leaf"] for i in c["child_ids"]]
            leaves += [c for c in queue if c["is_leaf"]]
            found = self.chunks.get_many(children)
            queue = [found[i] for i in children if i in found]
        out = []
        for c in leaves[:GRAPH_EXTRA]:
            if c["chunk_id"] not in seen:
                seen[c["chunk_id"]] = c
                out.append(c["chunk_id"])
        # Điều khoản được dẫn chiếu nhưng chưa nạp: tìm nội dung gần nhất trong văn bản thay thế.
        missing = self.graph.query(MISSING, ids=seeds)
        for document in list(dict.fromkeys(m["fallback"] for m in missing if m["fallback"]))[:2]:
            out += self._find(seen, query.question, 1, document)
        return out

    # --- quan hệ

    def facts(self, chunks, day):
        """Fact của các chunk đã chọn. Fact mà luật và nội quy ghi khác nhau đứng đầu."""
        order = {c["chunk_id"]: n for n, c in enumerate(chunks)}
        rows = self.graph.query(FACTS, ids=list(order))
        others = {}
        if rows:
            for r in self.graph.query(OTHER_VALUES, ids=[r["id"] for r in rows], company=self.company):
                if not self.validity.note(r["document_id"], day):
                    others.setdefault(r["fact"], []).append(r)
        for r in rows:
            r["others"] = [] if self.validity.note(r["document_id"], day) else others.get(r["id"], [])[:3]
        return sorted(rows, key=lambda r: (not r["others"], order[r["chunk_id"]], r["id"]))
