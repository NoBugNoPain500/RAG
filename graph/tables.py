"""Các bảng CSV: export_csv.py ghi, build_from_csv.py đọc."""
import csv
import hashlib
import json

from embedding.config import ENV_FILE

from .extract import clean, rows_of
from .ontology import normalize

CSV_DIR = ENV_FILE.parent / "output" / "graph_csv" / "csv"

COLUMNS = {
    "chunks": ["chunk_id", "document_id", "citation", "text_sha256", "model", "status", "error",
               "entity_count", "relation_count"],
    "entities": ["chunk_id", "document_id", "entity_id", "name", "type", "description", "issue"],
    "relations": ["chunk_id", "document_id", "source_id", "source_name", "type", "target_id", "target_name",
                  "value", "condition", "description", "evidence", "issue"],
    "name_pairs": ["name_a", "name_b", "same", "reason"],
    "communities": ["community_id", "level", "parent_id", "title", "summary", "findings", "member_ids",
                    "member_names", "chunk_ids"],
}
LISTS = ("findings", "member_ids", "member_names", "chunk_ids")  # cột chứa danh sách, ghi dạng JSON


class TableError(ValueError):
    """File CSV thiếu, sai cột hoặc không khớp dữ liệu hiện tại."""


def write_table(folder, name, rows):
    """utf-8-sig để Excel hiện đúng tiếng Việt. Ghi qua file tạm nên không để lại file dở."""
    folder.mkdir(parents=True, exist_ok=True)
    temp = folder / f"{name}.tmp"
    with temp.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, COLUMNS[name])
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v, ensure_ascii=False) if k in LISTS else v for k, v in row.items()})
    temp.replace(folder / f"{name}.csv")


def read_table(folder, name):
    path = folder / f"{name}.csv"
    if not path.exists():
        raise TableError(f"thiếu {path}. graph.export_csv chưa chạy xong?")
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        lacking = set(COLUMNS[name]) - set(reader.fieldnames or [])
        if lacking:
            raise TableError(f"{path.name} thiếu cột: {', '.join(sorted(lacking))}")
        rows = list(reader)
    for n, row in enumerate(rows, 2):
        if None in row or None in row.values():
            raise TableError(f"{path.name}, bản ghi {n}: số cột không đúng")
        for k in LISTS:
            if k in row:
                try:
                    row[k] = json.loads(row[k])
                except ValueError as exc:
                    raise TableError(f"{path.name}, bản ghi {n}: cột {k} không phải JSON") from exc
    return rows


def fingerprint(chunk):
    return hashlib.sha256(chunk["embed_text"].encode()).hexdigest()


def text_of(row, key):
    value = row.get(key)
    return "" if value is None else str(value)


def extraction_rows(output, chunk, ontology):
    """Một chunk -> các dòng của entities.csv và relations.csv.

    Ghi cả dòng sẽ bị loại, kèm lý do ở cột issue, để bạn đọc và đánh giá model.
    """
    cid, doc = chunk["chunk_id"], chunk["file_metadata"]["document_id"]
    raw_entities, raw_relations = rows_of(output, "entities"), rows_of(output, "relations")
    kept, _, dropped = clean(output, chunk, ontology)
    kept = {normalize(e["name"]) for e in kept}
    why = {normalize(d["what"]): d["why"] for d in dropped if d["kind"] == "thực thể"}
    names = {text_of(e, "id"): text_of(e, "name") for e in raw_entities}
    entities = []
    for e in raw_entities:
        key = normalize(text_of(e, "name").replace("**", ""))
        entities.append({"chunk_id": cid, "document_id": doc, "entity_id": text_of(e, "id"),
                         **{k: text_of(e, k) for k in ("name", "type", "description")},
                         "issue": "" if key in kept else why.get(key, "bị loại")})
    relations = []
    for r in raw_relations:
        _, good, bad = clean({"entities": raw_entities, "relations": [r]}, chunk, ontology)
        issue = "" if good else next((d["why"] for d in bad if d["kind"] == "quan hệ"), "bị loại")
        a, b = text_of(r, "source"), text_of(r, "target")
        relations.append({"chunk_id": cid, "document_id": doc, "source_id": a, "source_name": names.get(a, ""),
                          "target_id": b, "target_name": names.get(b, ""), "issue": issue,
                          **{k: text_of(r, k) for k in ("type", "value", "condition", "description", "evidence")}})
    return entities, relations


def read_extractions(folder):
    """entities.csv + relations.csv -> {chunk_id: câu trả lời gốc của LLM}."""
    outputs = {}
    for r in read_table(folder, "entities"):
        outputs.setdefault(r["chunk_id"], {"entities": [], "relations": []})["entities"].append(
            {"id": r["entity_id"], **{k: r[k] for k in ("name", "type", "description")}})
    for r in read_table(folder, "relations"):
        outputs.setdefault(r["chunk_id"], {"entities": [], "relations": []})["relations"].append(
            {"source": r["source_id"], "target": r["target_id"],
             **{k: r[k] for k in ("type", "value", "condition", "description", "evidence")}})
    return outputs
