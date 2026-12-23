"""Kiểm tra chất lượng: đối chiếu chunk với file gốc, độc lập với bước tách."""
import re

HEADER = re.compile(r"^#{1,6}\s+\S")


def validate(chunks, source_lines, body_start, max_words, warnings=()):
    by_id = {c["chunk_id"]: c for c in chunks}
    return [
        _check("Không mất, không lặp nội dung", _coverage(chunks, by_id, source_lines, body_start)),
        _check("Đủ số Điều so với file gốc", _articles(chunks, source_lines, body_start)),
        _check("Mã chunk không trùng", [] if len(by_id) == len(chunks) else ["có chunk_id trùng"]),
        _check("Liên kết cha/con/trước/sau khớp hai chiều", _links(chunks, by_id)),
        _check("Số dòng nguồn trỏ đúng nội dung", _positions(chunks, source_lines)),
        _check(f"Chunk lá không quá {max_words} từ", _lengths(chunks, max_words, warnings)),
    ]


def _check(name, problems):
    return {"name": name, "ok": not problems, "problems": problems[:20]}


def _coverage(chunks, by_id, source_lines, body_start):
    def words(c):
        if c["is_leaf"]:
            return [(w, c["chunk_id"]) for w in c["text"].split()]
        own = [(w, c["chunk_id"]) for w in c["lead_text"].split()]
        return own + [x for i in c["child_ids"] if i in by_id for x in words(by_id[i])]

    got = [x for c in chunks if c["parent_id"] is None for x in words(c)]
    want = [(w, no) for no, l in enumerate(source_lines[body_start - 1:], body_start)
            if not HEADER.match(l) for w in l.split()]
    for (g, cid), (w, no) in zip(got, want):
        if g != w:
            return [f"lệch tại dòng {no}, chunk {cid}: gốc '{w}', chunk '{g}'"]
    if len(got) != len(want):
        return [f"file gốc có {len(want)} từ, các chunk có {len(got)} từ"]
    return []


def _articles(chunks, source_lines, body_start):
    want = sum(bool(re.match(r"^#+\s+Điều\s+\d", l)) for l in source_lines[body_start - 1:])
    got = sum(c["level"] == "dieu" for c in chunks)
    return [] if want == got else [f"file gốc có {want} Điều, kết quả có {got}"]


def _links(chunks, by_id):
    bad = []
    for c in chunks:
        cid = c["chunk_id"]
        for key in ("parent_id", "prev_id", "next_id"):
            if c[key] and c[key] not in by_id:
                bad.append(f"{cid}: {key} trỏ tới chunk không tồn tại")
        for a, b in (("next_id", "prev_id"), ("prev_id", "next_id")):
            other = by_id.get(c[a])
            if other and (other[b] != cid or other["parent_id"] != c["parent_id"]):
                bad.append(f"{cid}: {a} không khớp hai chiều")
        if c["parent_id"] in by_id and cid not in by_id[c["parent_id"]]["child_ids"]:
            bad.append(f"{cid}: chunk cha không liệt kê chunk này")
        for child in c["child_ids"]:
            if child not in by_id or by_id[child]["parent_id"] != cid:
                bad.append(f"{cid}: chunk con {child} không trỏ ngược lại")
        if c["is_leaf"] == bool(c["child_ids"]):
            bad.append(f"{cid}: is_leaf không khớp child_ids")
    return bad


def _positions(chunks, source_lines):
    bad = []
    for c in chunks:
        s = c["source"]
        lines = [l for l in source_lines[s["start_line"] - 1:s["end_line"]] if not HEADER.match(l)]
        if " ".join(c["text"].split()) not in " ".join(" ".join(lines).split()):
            bad.append(f"{c['chunk_id']}: không khớp dòng {s['start_line']}–{s['end_line']}")
    return bad


def _lengths(chunks, max_words, warnings):
    noted = " ".join(w["message"] for w in warnings)
    return [f"{c['chunk_id']}: {c['word_count']} từ" for c in chunks
            if c["is_leaf"] and c["word_count"] > max_words and f"{c['chunk_id']}:" not in noted]
