"""Ghi và đọc graph trong Neo4j. Mọi node của hệ thống này mang nhãn KG."""
from collections import defaultdict
from dataclasses import dataclass, field

from neo4j import GraphDatabase
from neo4j.exceptions import DriverError, Neo4jError

from embedding.config import ENV_FILE, ConfigError, env_reader

BATCH = 1000
LABELS = ("Document", "Chunk", "MissingRef", "Entity", "Fact", "Community")


class GraphStoreError(Exception):
    """Không đọc hoặc ghi được Neo4j."""


@dataclass(frozen=True)
class Neo4jSettings:
    uri: str
    user: str
    database: str
    password: str = field(default="", repr=False)


def load_neo4j_settings(env_file=ENV_FILE, environ=None):
    get = env_reader(env_file, environ)
    password = get("NEO4J_PASSWORD").strip()
    if not password:
        raise ConfigError("cần có NEO4J_PASSWORD")
    return Neo4jSettings(get("NEO4J_URI", "bolt://localhost:7687").strip(), get("NEO4J_USER", "neo4j").strip(),
                         get("NEO4J_DATABASE", "neo4j").strip(), password)


class GraphStore:
    def __init__(self, settings):
        self.database = settings.database
        self.driver = GraphDatabase.driver(settings.uri, auth=(settings.user, settings.password),
                                           connection_timeout=10, notifications_min_severity="OFF")
        try:
            self.driver.verify_connectivity()
        except (DriverError, Neo4jError) as exc:
            self.driver.close()
            raise GraphStoreError(f"không kết nối được Neo4j tại {settings.uri}: {exc}. "
                                  "Đã chạy './neo4j.sh start' chưa?") from exc

    def close(self):
        self.driver.close()

    def replace(self, nodes, edges):
        """Thay toàn bộ graph trong MỘT giao dịch: người đọc thấy bản cũ hoặc bản mới, không thấy bản dở.

        nodes: {nhãn: [thuộc tính, có id]}
        edges: {(nhãn đầu, TÊN_CẠNH, nhãn cuối): [{a, b, props}]}
        """
        with self.driver.session(database=self.database) as session:
            try:
                for label in LABELS:
                    session.run(f"CREATE CONSTRAINT kg_{label.lower()}_id IF NOT EXISTS "
                                f"FOR (n:{label}) REQUIRE n.id IS UNIQUE").consume()
                session.execute_write(self._replace, nodes, edges)
            except (DriverError, Neo4jError) as exc:
                raise GraphStoreError(f"ghi Neo4j thất bại, graph cũ được giữ nguyên: {exc}") from exc

    @staticmethod
    def _replace(tx, nodes, edges):
        tx.run("MATCH (n:KG) DETACH DELETE n").consume()
        # Tạo hết node trước, rồi mới tạo cạnh: hai đầu của mọi cạnh chắc chắn đã có.
        for label, rows in nodes.items():
            for i in range(0, len(rows), BATCH):
                tx.run(f"UNWIND $rows AS r CREATE (n:KG:{label}) SET n = r", rows=rows[i:i + BATCH]).consume()
        for (a, name, b), rows in edges.items():
            made = 0
            for i in range(0, len(rows), BATCH):
                made += tx.run(f"UNWIND $rows AS r MATCH (a:{a} {{id: r.a}}), (b:{b} {{id: r.b}}) "
                               f"CREATE (a)-[x:{name}]->(b) SET x = r.props",
                               rows=rows[i:i + BATCH]).consume().counters.relationships_created
            # MATCH không thấy node thì Neo4j lặng lẽ bỏ qua, nên phải tự đếm.
            if made != len(rows):
                raise GraphStoreError(f"cạnh {a}-{name}->{b}: cần {len(rows)}, chỉ tạo được {made}; đã hủy, "
                                      "graph cũ được giữ nguyên")

    def query(self, text, **params):
        try:
            return [r.data() for r in self.driver.execute_query(
                text, params, database_=self.database, routing_="r").records]
        except (DriverError, Neo4jError) as exc:
            raise GraphStoreError(f"truy vấn Neo4j lỗi: {exc}") from exc


def to_rows(chunks, reference_edges, missing, entities, facts, edges, communities, vectors, embedding_model):
    """Đổi kết quả trong bộ nhớ thành node và cạnh cho Neo4j."""
    nodes, rel = {k: [] for k in LABELS}, defaultdict(list)

    def link(a_label, a, name, b_label, b, **props):
        rel[a_label, name, b_label].append({"a": a, "b": b, "props": props})

    documents = {c["file_metadata"]["document_id"]: c["file_metadata"] for c in chunks.values()}
    for doc, meta in documents.items():
        keep = ("title", "so_hieu", "status", "issue_date", "effective_date", "content_scope", "category")
        nodes["Document"].append({"id": doc, **{k: str(meta[k]) for k in keep if meta.get(k)}})
    for c in chunks.values():
        nodes["Chunk"].append({"id": c["chunk_id"], "document_id": c["file_metadata"]["document_id"],
                               **{k: c[k] for k in ("level", "is_leaf", "citation", "numbering", "text")}})
        if c["parent_id"]:
            link("Chunk", c["chunk_id"], "CHILD_OF", "Chunk", c["parent_id"])
        else:
            link("Chunk", c["chunk_id"], "IN_DOCUMENT", "Document", c["file_metadata"]["document_id"])
        if c["next_id"]:
            link("Chunk", c["chunk_id"], "NEXT", "Chunk", c["next_id"])
    for (a, b), props in reference_edges.items():
        link("Chunk", a, "REFERS_TO", "Document" if b in documents else "Chunk", b, **props)
    for m in missing.values():
        nodes["MissingRef"].append({k: v for k, v in m.items() if k != "sources"})
        for cid, text in m["sources"].items():
            link("Chunk", cid, "REFERS_TO", "MissingRef", m["id"], text=text, precision="missing")
    for e in entities.values():
        nodes["Entity"].append({k: v for k, v in e.items() if not k.startswith("_")})
        for cid in e["_chunks"]:
            link("Chunk", cid, "MENTIONS", "Entity", e["id"])
    for f in facts.values():
        nodes["Fact"].append({k: v for k, v in f.items() if k not in ("source", "target", "chunk_id")})
        link("Fact", f["id"], "SUBJECT", "Entity", f["source"])
        link("Fact", f["id"], "OBJECT", "Entity", f["target"])
        link("Fact", f["id"], "STATED_IN", "Chunk", f["chunk_id"])
    for (a, kind, b), weight in edges.items():
        link("Entity", a, kind, "Entity", b, weight=weight)
    for c, vector in zip(communities, vectors):
        nodes["Community"].append({
            **{k: c[k] for k in ("id", "level", "title", "summary", "findings", "chunk_ids")},
            "size": len(c["members"]), "embedding": [float(x) for x in vector], "embedding_model": embedding_model})
        for e in c["members"]:
            link("Entity", e, "IN_COMMUNITY", "Community", c["id"])
        if c["parent_id"]:
            link("Community", c["id"], "CHILD_OF", "Community", c["parent_id"])
    return nodes, dict(rel)
