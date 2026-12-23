"""Tìm dẫn chiếu "điểm c khoản 1 Điều 34 của Luật này" và nối tới đúng chunk. Không dùng LLM."""
import re
from dataclasses import dataclass

from .ontology import normalize

LETTERS = "abcdđefghijklmnopqrstuvwxyz"
SEP = r"(?:\s*(?:,|–|-|&|và|hoặc|đến)\s*(?:và\s+|hoặc\s+)?)"
L = r"[a-zđ](?:\.[ivx]+)?(?!\w)"
N = r"\d+[a-zđ]?(?![\w/])"
DIEM = rf"(?<!địa )(?<!thời )(?<!đặc )(?:các\s+)?điểm\s+{L}(?:{SEP}(?:điểm\s+)?{L})*"
KHOAN = rf"(?:các\s+)?khoản\s+(?:này|{N}(?:{SEP}{N})*)"
UNIT = rf"(?:{DIEM}\s+{KHOAN}|{KHOAN}|{DIEM})"
BACK = rf"{KHOAN}(?:\s+{DIEM})?|{DIEM}"
DIEU = rf"(?:các\s+)?Điều\s+(?:này|{N}(?:{SEP}(?:Điều\s+)?{N}(?!\s+(?:ngày|tháng|năm)))*)"
PATTERN = re.compile(
    rf"(?P<front>{UNIT}(?:{SEP}{UNIT})*)?\s*(?P<dieu>{DIEU})(?P<back>\s+(?:{BACK})(?:{SEP}(?:{BACK}))*)?"
    rf"|(?P<alone>{UNIT}(?:{SEP}{UNIT})*)", re.I)
# Có năm, hoặc kiểu cũ "12/CP". Mẫu biểu như "01/TNDN" không phải văn bản.
NUMBER = re.compile(r"\b\d+/(?:\d{4}/[A-ZĐ]+[A-ZĐ0-9-]*|(?:NĐ-)?CP|QĐ-TTg)\b")
SELF = re.compile(r"(?:Luật|Bộ luật|Nội quy|Nghị định|Thông tư)(?:\s+lao động)?\s+này", re.I)
LINK = re.compile(r"[\s*]*(?:(?:của|trong|tại|thuộc)\s+)?\**", re.I)
JOIN = re.compile(rf"[\s*]*(?:{SEP})?[\s*]*$", re.I)


@dataclass(frozen=True)
class Target:
    document: str  # document_id nếu đã nạp, số hiệu nếu chưa có
    dieu: str = ""
    khoan: str = ""
    diem: str = ""
    numbering: str = "official"

    def label(self):
        parts = [("điểm", self.diem), ("khoản", self.khoan), ("Điều", self.dieu)]
        return " ".join(f"{n} {v}" for n, v in parts if v) or "cả văn bản"


def expand(text, pattern, order=None):
    """'1, 2 và 5–7' -> [1, 2, 5, 6, 7]; 'a–d' -> [a, b, c, d]."""
    out, last, end = [], None, 0
    for m in re.finditer(pattern, text, re.I):
        value = m[0].lower().split(".")[0]
        gap = text[end:m.start()]
        if last and re.fullmatch(r"\s*(?:–|-|đến)\s*(?:điều\s+|khoản\s+|điểm\s+)?", gap, re.I):
            if order:
                out += list(order[order.index(last) + 1:order.index(value)])
            elif last.isdigit() and value.isdigit() and 0 < int(value) - int(last) <= 60:
                out += [str(i) for i in range(int(last) + 1, int(value))]
        out.append(value)
        last, end = value, m.end()
    return list(dict.fromkeys(out))


def parse_units(text):
    """'điểm b khoản 1 và khoản 2' -> [(1, b), (2, '')]. 'này' giữ nguyên để tính theo ngữ cảnh."""
    out, pending = [], []
    for m in re.finditer(rf"(?P<d>{DIEM})|(?P<k>{KHOAN})", text, re.I):
        if m["d"]:
            letters = expand(re.sub(r"điểm|các", " ", m["d"], flags=re.I), L, LETTERS)
            pending.append(("d", letters))
        else:
            body = re.sub(r"^(?:các\s+)?khoản\s+", "", m["k"], flags=re.I)
            pending.append(("k", ["này"] if body.lower() == "này" else expand(body, N)))
    return pending


def combine(tokens, letters_first):
    """Ghép điểm với khoản đứng sau nó (letters_first) hoặc đứng trước nó."""
    out, i = [], 0
    while i < len(tokens):
        kind, values = tokens[i]
        nxt = tokens[i + 1] if i + 1 < len(tokens) else (None, None)
        if letters_first and kind == "d":
            # "điểm a, điểm b khoản 1": gom mọi điểm liên tiếp tới khoản kế tiếp.
            while nxt[0] == "d":
                values, i = values + nxt[1], i + 1
                nxt = tokens[i + 1] if i + 1 < len(tokens) else (None, None)
            owners = nxt[1] if nxt[0] == "k" else [""]
            out += [(k, d) for k in owners for d in values]
            i += 2 if nxt[0] == "k" else 1
        elif not letters_first and kind == "k" and nxt[0] == "d":
            out += [(k, d) for k in values for d in nxt[1]]
            i += 2
        else:
            out += [(v, "") if kind == "k" else ("", v) for v in values]
            i += 1
    return out


class ReferenceLinker:
    def __init__(self, chunks, ontology):
        self.chunks = {c["chunk_id"]: c for c in chunks}
        self.docs, self.by_number, self.index = {}, {}, {}
        for c in chunks:
            meta = c["file_metadata"]
            doc = meta["document_id"]
            if doc not in self.docs:
                self.docs[doc] = meta
                for number in str(meta.get("so_hieu") or "").split("|"):
                    if number.strip():
                        self.by_number[number.strip().upper()] = doc
            self._add(doc, c)
        data = ontology.data
        self.known = data["known_documents"]
        self.names = self._names(data["document_names"])
        self.source_names = {d: self._names(t) for d, t in data["document_names_by_source"].items()}

    @staticmethod
    def _names(table):
        return sorted(((normalize(k), v) for k, v in table.items()), key=lambda x: -len(x[0]))

    def _add(self, doc, chunk):
        path = {p["type"]: p["number"].lower() for p in chunk["ref_path"]}
        if "dieu" not in path or chunk["level"] not in ("dieu", "khoan", "diem"):
            return
        letters = [""]
        if "diem" in path:
            ends = re.split(r"–", path["diem"])
            a, b = LETTERS.index(ends[0]), LETTERS.index(ends[-1])
            letters = LETTERS[a:b + 1] if a <= b else ends
        for d in letters:
            key = (doc, chunk["numbering"], path["dieu"], path.get("khoan", ""), d)
            self.index.setdefault(key, chunk["chunk_id"])

    def find(self, target):
        """(chunk_id, 'exact' | 'partial') hoặc (None, 'missing')."""
        doc = target.document
        if doc not in self.docs:
            return None, "missing"
        wanted = (target.dieu, target.khoan, target.diem)
        for got in dict.fromkeys((wanted, (target.dieu, target.khoan, ""), (target.dieu, "", target.diem),
                                  (target.dieu, "", ""))):
            cid = self.index.get((doc, target.numbering, *got))
            if cid:
                return cid, "exact" if got == wanted or self._contains(cid, target, got) else "partial"
        return None, "missing"

    def _contains(self, chunk_id, target, got):
        """Chunk tìm được lớn hơn điều cần tìm: khoản/điểm đó có thật bên trong không?"""
        text = self.chunks[chunk_id]["text"]
        if target.khoan and not got[1]:
            m = re.search(rf"^{re.escape(target.khoan)}\.\s.*?(?=^\d+[a-zđ]?\.\s|\Z)", text, re.M | re.S)
            if not m:
                return False
            text = m[0]
        if target.diem and not got[2]:
            return re.search(rf"^\s*-\s+\**(?:{target.diem}\)|Điểm [^:]*\b{target.diem}\b)", text, re.M | re.I) is not None
        return True

    def _document_after(self, text, pos, source):
        """Tên văn bản ngay sau dẫn chiếu: (document, tìm thấy, vị trí kết thúc)."""
        start = LINK.match(text, pos).end()
        rest = text[start:start + 140]
        if m := SELF.match(rest):
            return source, True, start + m.end()
        if re.match(r"(?:Luật|Bộ luật|Nghị định|Thông tư)\b", rest, re.I):
            m = NUMBER.search(rest)
            if m and not re.search(r"[.;,()]", rest[:m.start()]):
                return self._document(m[0]), True, start + m.end()
        plain = normalize(rest)
        for name, value in self.source_names.get(source, []) + self.names:
            if plain == name or plain.startswith(name + " "):
                return self._document(value), True, start + len(name)
        if re.match(r"(?:Luật|Bộ luật|Nghị định|Thông tư|Nội quy)\s+\w", rest, re.I):
            return None, True, start  # có nêu văn bản nhưng không biết là văn bản nào
        return None, False, pos

    def _document(self, value):
        return self.by_number.get(value.upper(), value)

    def parse(self, chunk):
        """[(Target hoặc None nếu mơ hồ, đoạn chữ gốc)]"""
        text = chunk["text"]
        source = chunk["file_metadata"]["document_id"]
        here = {p["type"]: p["number"].lower() for p in chunk["ref_path"]}
        found = []
        for m in PATTERN.finditer(text):
            doc, named, end = self._document_after(text, m.end(), source)
            found.append([m, doc, named])
        # "Điều 4, Điều 25 và Điều 40 trong Nội quy": tên văn bản ở cuối áp dụng cho cả dãy.
        for left, right in zip(reversed(found[:-1]), reversed(found[1:])):
            between = text[left[0].end():right[0].start()]
            if not left[2] and right[2] and left[0]["dieu"] and between.strip(" *") and JOIN.fullmatch(between):
                left[1], left[2] = right[1], True

        # "khoản 1 Điều 2 và ... khoản 3 Điều 2 của Luật X": cả hai đều là Điều 2 của Luật X.
        for i, (m, _, named) in enumerate(found):
            if not named and m["dieu"]:
                for later, doc, later_named in found[i + 1:]:
                    if "\n" in text[m.end():later.start()]:
                        break
                    if later_named and later["dieu"] and normalize(later["dieu"]) == normalize(m["dieu"]):
                        found[i][1:] = [doc, True]
                        break

        out = []
        for m, doc, named in found:
            raw = " ".join(m[0].split())
            if named and doc is None:
                out.append((None, raw))
                continue
            this = m["alone"] or re.search(r"này", m["dieu"], re.I)
            if not named:
                doc = source
                # Bản tổng hợp dùng số nội bộ: "Điều 15" trong đó có thể là của văn bản khác.
                if chunk["numbering"] == "internal" and not this:
                    out.append((None, raw))
                    continue
            numbers = [here.get("dieu", "")] if this else expand(m["dieu"], N)
            front = combine(parse_units(m["front"] or m["alone"] or ""), True)
            back = combine(parse_units(m["back"] or ""), False)
            if this and not front and not back:
                continue  # "Điều này" đứng một mình: chính nó, hoặc chỉ là đại từ
            # "Điều này" ở phần đánh số nội bộ là điều nội bộ, không phải điều luật cùng số.
            numbering = chunk["numbering"] if this else "official"
            targets = []
            for i, n in enumerate(numbers):
                units = (front if i == 0 else []) + (back if i == len(numbers) - 1 else [])
                targets += [Target(doc, n, k, d, numbering) for k, d in units] or [Target(doc, n, numbering=numbering)]
            for t in targets:
                if t.khoan == "này" or (this and t.diem and not t.khoan):
                    if m["alone"] and not re.search(r"này", raw, re.I):
                        continue  # "(điểm a)" chỉ là chú thích
                    t = Target(doc, t.dieu, here.get("khoan", ""), t.diem, numbering)
                    if not t.diem:
                        continue
                if t.dieu:
                    out.append((t, raw))
        # Văn bản được nhắc bằng số hiệu mà không kèm Điều.
        for m in NUMBER.finditer(text):
            doc = self._document(m[0])
            if doc != source and not any(t and t.document == doc for t, _ in out):
                out.append((Target(doc), m[0]))
        return out

    def _explain(self, document):
        """Vì sao thiếu, và tài liệu nào đang có nội dung gần nhất để tìm thay."""
        number = str(self.docs.get(document, {}).get("so_hieu") or document)
        known = self.known.get(number, {})
        info = {"document": number, "document_name": known.get("name", ""), "fallback": ""}
        if document in self.docs:
            return {**info, "reason": "văn bản đã nạp nhưng không có điều khoản này", "fallback": document}
        new = known.get("replaced_by")
        if not new:
            return {**info, "reason": "văn bản chưa được nạp"}
        new_name = self.known.get(new, {}).get("name", "")
        return {**info, "reason": f"văn bản chưa được nạp và đã được thay bằng {f'{new_name} ({new})' if new_name else new}",
                "fallback": self.by_number.get(new, "")}

    def link(self):
        """(cạnh giữa các chunk, dẫn chiếu tới thứ chưa có, dẫn chiếu mơ hồ)."""
        edges, missing, ambiguous = {}, {}, []
        for c in self.chunks.values():
            if not c["is_leaf"]:
                continue  # nội dung chunk cha đã có trong các con
            for target, raw in self.parse(c):
                if target is None:
                    ambiguous.append({"chunk_id": c["chunk_id"], "text": raw})
                    continue
                if target.document in self.docs and not target.dieu:
                    edges.setdefault((c["chunk_id"], target.document),
                                     {"text": raw, "precision": "document"})
                    continue
                cid, precision = self.find(target)
                if cid is None:
                    key = f"{target.document}|{target.dieu}|{target.khoan}|{target.diem}"
                    row = missing.setdefault(key, {"id": key, "label": target.label(), "sources": {},
                                                   **self._explain(target.document)})
                    row["sources"].setdefault(c["chunk_id"], raw)
                elif cid != c["chunk_id"] and not c["chunk_id"].startswith(cid + "__"):
                    old = edges.get((c["chunk_id"], cid))
                    if not old or (old["precision"] == "partial" and precision == "exact"):
                        edges[c["chunk_id"], cid] = {"text": raw, "precision": precision}
        return edges, missing, ambiguous
