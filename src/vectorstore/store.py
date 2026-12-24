"""Lưu và tìm chunk trong Qdrant.

Chunk lá có vector ngữ nghĩa ("dense") và vector từ khóa ("sparse"). Chunk cha được lưu
không kèm vector: không hiện trong kết quả tìm, nhưng lấy được bằng get() để thêm ngữ cảnh.
"""
import hashlib
import re
import uuid
from dataclasses import dataclass, field

from qdrant_client import QdrantClient, models

from embedding.config import ENV_FILE, ConfigError, env_reader

from .sparse import document_vector, query_vector

BATCH = 64
NAMESPACE = uuid.UUID("6f1c1c0e-0d0b-5c39-9a53-6b1b8f1d5a11")


class StoreError(Exception):
    """Không đọc hoặc ghi được Qdrant."""


@dataclass(frozen=True)
class QdrantSettings:
    url: str
    path: str
    collection: str
    api_key: str = field(default="", repr=False)


def load_qdrant_settings(env_file=ENV_FILE, environ=None):
    get = env_reader(env_file, environ)
    url = get("QDRANT_URL").strip()
    if url and not re.match(r"https?://", url):
        raise ConfigError("QDRANT_URL phải bắt đầu bằng http:// hoặc https://")
    # Đường dẫn tương đối tính từ thư mục gốc dự án, không phụ thuộc nơi chạy lệnh.
    path = str(ENV_FILE.parent / get("QDRANT_PATH", "qdrant_data").strip())
    return QdrantSettings(url, path, get("QDRANT_COLLECTION", "law_chunks").strip(),
                          get("QDRANT_API_KEY").strip())


def open_client(settings):
    if settings.url:
        client = QdrantClient(url=settings.url, api_key=settings.api_key or None, timeout=30)
        try:
            client.get_collections()
        except Exception as exc:
            raise StoreError(f"không kết nối được Qdrant tại {settings.url}: {exc}") from exc
        return client
    try:
        return QdrantClient(path=settings.path)
    except RuntimeError as exc:
        raise StoreError(f"không mở được {settings.path}, có thể chương trình khác đang dùng: {exc}") from exc


def point_id(chunk_id):
    return str(uuid.uuid5(NAMESPACE, chunk_id))


class ChunkStore:
    def __init__(self, client, base_name, embedding_settings):
        self.client = client
        s = embedding_settings
        parts = [base_name, s.model.rstrip("/").split("/")[-1]]
        if s.mode == "api" and s.api_dimensions:
            parts.append(str(s.api_dimensions))
        self.collection = "__".join(re.sub(r"[^A-Za-z0-9_.-]+", "-", p) for p in parts)
        self._signature = f"{s.model}\n{s.document_prefix}\n"

    def exists(self):
        return self.client.collection_exists(self.collection)

    def content_hash(self, chunk):
        """Đổi khi nội dung đem embedding, model hoặc tiền tố đổi."""
        return hashlib.sha256((self._signature + chunk["embed_text"]).encode()).hexdigest()

    def load_vectors(self, chunks):
        """Vector đã lưu và còn dùng được: {chunk_id: vector}."""
        if not self.exists():
            return {}
        found, leaves = {}, {point_id(c["chunk_id"]): c for c in chunks if c["is_leaf"]}
        ids = list(leaves)
        for i in range(0, len(ids), 256):
            for p in self.client.retrieve(self.collection, ids[i:i + 256], with_vectors=["dense"],
                                          with_payload=["content_hash"]):
                chunk = leaves[str(p.id)]
                if p.vector and p.payload.get("content_hash") == self.content_hash(chunk):
                    found[chunk["chunk_id"]] = p.vector["dense"]
        return found

    def prepare(self, size):
        if self.exists():
            stored = self.client.get_collection(self.collection).config.params.vectors["dense"].size
            if stored != size:
                raise StoreError(f"collection {self.collection} có vector {stored} chiều, "
                                 f"model đang trả {size} chiều; hãy đổi QDRANT_COLLECTION")
            return
        self.client.create_collection(
            self.collection,
            vectors_config={"dense": models.VectorParams(size=size, distance=models.Distance.COSINE)},
            sparse_vectors_config={"sparse": models.SparseVectorParams(modifier=models.Modifier.IDF)})
        if not self._embedded():
            for name in ("document_id", "chunk_id", "level"):
                self.client.create_payload_index(self.collection, name, models.PayloadSchemaType.KEYWORD)

    def _embedded(self):
        return hasattr(self.client._client, "location")

    def upsert(self, chunks, vectors):
        points = []
        for c in chunks:
            payload = {**c, "document_id": c["file_metadata"]["document_id"]}
            vector = {}
            if c["is_leaf"]:
                payload["content_hash"] = self.content_hash(c)
                sparse = document_vector(c["embed_text"])
                vector = {"dense": list(map(float, vectors[c["chunk_id"]])),
                          "sparse": models.SparseVector(indices=list(sparse), values=list(sparse.values()))}
            points.append(models.PointStruct(id=point_id(c["chunk_id"]), vector=vector, payload=payload))
        for i in range(0, len(points), BATCH):
            self.client.upsert(self.collection, points[i:i + BATCH], wait=True)

    def stored_ids(self):
        """{document_id: {chunk_id, ...}} đang có trong collection."""
        out, offset = {}, None
        while True:
            points, offset = self.client.scroll(self.collection, limit=1000, offset=offset,
                                                with_payload=["document_id", "chunk_id"])
            for p in points:
                out.setdefault(p.payload["document_id"], set()).add(p.payload["chunk_id"])
            if offset is None:
                return out

    def delete(self, chunk_ids):
        ids = [point_id(i) for i in chunk_ids]
        for i in range(0, len(ids), 256):
            self.client.delete(self.collection, models.PointIdsList(points=ids[i:i + 256]), wait=True)

    def get(self, chunk_id):
        found = self.client.retrieve(self.collection, [point_id(chunk_id)])
        return found[0].payload if found else None

    def get_many(self, chunk_ids):
        """{chunk_id: chunk}, bỏ qua ID không có."""
        ids = [point_id(i) for i in chunk_ids]
        return {p.payload["chunk_id"]: p.payload for p in self.client.retrieve(self.collection, ids)} if ids else {}

    def documents(self):
        """{document_id: metadata của tài liệu}."""
        out, offset = {}, None
        while True:
            points, offset = self.client.scroll(self.collection, limit=1000, offset=offset,
                                                with_payload=["document_id", "file_metadata"])
            for p in points:
                out.setdefault(p.payload["document_id"], p.payload["file_metadata"])
            if offset is None:
                return out

    def search(self, text, dense, limit=5, document_id=None, mode="hybrid"):
        """Trả về [(điểm, chunk)]. document_id: một ID hoặc danh sách ID. mode: hybrid | dense | sparse."""
        where = None
        if document_id:
            wanted = [document_id] if isinstance(document_id, str) else list(document_id)
            where = models.Filter(must=[models.FieldCondition(key="document_id", match=models.MatchAny(any=wanted))])
        sparse = query_vector(text)
        sparse = models.SparseVector(indices=list(sparse), values=list(sparse.values()))
        queries = {"dense": list(map(float, dense)), "sparse": sparse}
        if mode == "hybrid":
            pool = max(limit * 4, 20)
            result = self.client.query_points(
                self.collection, limit=limit, with_payload=True,
                query=models.FusionQuery(fusion=models.Fusion.RRF),
                prefetch=[models.Prefetch(query=q, using=name, limit=pool, filter=where)
                          for name, q in queries.items()])
        else:
            result = self.client.query_points(self.collection, query=queries[mode], using=mode,
                                              query_filter=where, limit=limit, with_payload=True)
        return [(p.score, p.payload) for p in result.points]
