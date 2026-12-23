"""Áp dụng quy tắc tách của docs/specs/01-chunking.md lên cây đã đọc."""
import re
import textwrap

from .parser import DocumentError, Line

SENTENCE_GAP = re.compile(r"(?<=[.;!?])\s+")
PREFIX = {"khoan": "K", "diem": "P", "tiet": "T"}
NAMES = {"chuong": "Chương", "muc": "Mục", "dieu": "Điều",
         "khoan": "Khoản", "diem": "điểm", "tiet": "tiết", "part": "phần",
         "intro": "phần mở đầu", "tail": "phần cuối"}
INTERNAL_NOTE = "(đánh số nội bộ của tài liệu tổng hợp)"


def count_words(text):
    return len(text.split())


def to_text(lines):
    return textwrap.dedent("\n".join(l.text for l in lines)).strip("\n").rstrip()


def short_title(metadata):
    title = str(metadata.get("title") or metadata["document_id"])
    return re.split(r"\s*[(:]", title)[0].strip()


def numbering_of(metadata, path):
    if metadata.get("content_scope") != "curated_reference":
        return "official"
    headers = " ".join(p["header"] for p in path).upper()
    return "official" if "THEO SỐ ĐIỀU, KHOẢN CỦA LUẬT" in headers else "internal"


def split_sentences(text):
    """Cắt sau dấu kết câu khi phần tiếp theo mở đầu bằng chữ hoa (kể cả chữ có dấu)."""
    out, start = [], 0
    for m in SENTENCE_GAP.finditer(text):
        following = text[m.end():].lstrip("\"“(*")
        if following[:1].isupper() and text[start:m.start()].strip():
            out.append(text[start:m.start()])
            start = m.end()
    return out + [text[start:]]


def label_id(label):
    return label.replace("đ", "dd")


class Chunker:
    def __init__(self, document, source_name, max_words):
        self.doc = document
        self.source_name = source_name
        self.max_words = max_words
        self.chunks = []
        self.ids = {}
        self.warnings = list(document.warnings)

    def run(self):
        top, n_section = [], 0
        for s in self.doc.sections:
            path = [{k: p[k] for k in ("type", "number", "title")} for p in s.path]
            if s.kind == "dieu":
                suffix = f"D{label_id(s.number.lower())}"
            else:
                n_section += 1
                suffix = f"S{n_section:02d}"
            path.append({"type": s.kind, "number": s.number, "title": s.title})
            self.numbering = numbering_of(self.doc.metadata, s.path)
            top.append(self.emit(f"{self.doc.metadata['document_id']}__{suffix}", s.kind,
                                 path, s.lines, s, None, [], s.header_line))
        self.link(top)
        return self.chunks

    # --- tạo chunk -------------------------------------------------------

    def emit(self, cid, level, path, lines, node, parent, leads, start=None):
        """Tạo chunk cho `lines`; tách tiếp nếu quá dài. `node` giữ cấu trúc con."""
        lines = strip_blank(lines)
        text = to_text(lines)
        first = start or lines[0].no
        chunk = self.add(cid, level, path, text, parent, leads, first,
                         lines[-1].no if lines else first)
        # Số khoản chỉ có trong header thì phải tách, nếu không chunk Điều sẽ mất số khoản.
        unnumbered = node is not None and any(i.kind == "khoan" and i.unnumbered for i in node.items)
        if count_words(text) <= self.max_words and not unnumbered:
            return chunk

        has_parts = node is not None and (node.items or node.tail)
        children = (self.split_structure(chunk, path, node, leads) if has_parts
                    else self.split_text(chunk, path, lines, leads))
        if children:
            chunk["is_leaf"] = False
            chunk["child_ids"] = [c["chunk_id"] for c in children]
            self.link(children)
        else:
            self.warnings.append({"line": first, "message":
                f"{cid}: một câu dài {count_words(text)} từ, giữ nguyên dù vượt {self.max_words}"})
        return chunk

    def split_structure(self, chunk, path, node, leads):
        cid, children = chunk["chunk_id"], []
        lead = strip_blank(node.lead)
        if len(lead) == 1 and is_heading(lead[0].text):
            chunk["lead_text"] = to_text(lead)
            leads = leads + [chunk["lead_text"]]
        elif lead:
            children.append(self.emit(f"{cid}__INTRO", "intro",
                                      path + [step("intro")], lead, None, cid, leads))
        n_part = 0
        for group in self.group_items(node.items):
            kind = group[0].kind
            labels = [x for item in group for x in item.labels]
            if kind == "part":
                n_part += 1
                suffix, number = f"X{n_part:02d}", str(n_part)
            else:
                number = labels[0] if len(labels) == 1 else f"{labels[0]}–{labels[-1]}"
                ends = labels[:1] if len(labels) == 1 else [labels[0], labels[-1]]
                ident = "-".join(label_id(x) for x in ends)
                suffix = f"K{ident}" if kind == "khoan" else f"{PREFIX[kind]}_{ident}"
            single = group[0] if len(group) == 1 else None
            lines = [l for item in group for l in item.lines]
            title = single.title if single else ""
            children.append(self.emit(self.free_id(f"{cid}__{suffix}", lines[0].no), kind,
                                      path + [step(kind, number, title)],
                                      lines, single, cid, leads))
        tail = strip_blank(node.tail)
        if tail:
            children.append(self.emit(f"{cid}__TAIL", "tail",
                                      path + [step("tail")], tail, None, cid, leads))
        return children

    def free_id(self, cid, line):
        """Số khoản/điểm lặp trong một Điều (trích luật khác, biểu mẫu): lần sau thêm _2, _3."""
        if cid not in self.ids:
            return cid
        n = 2
        while f"{cid}_{n}" in self.ids:
            n += 1
        self.warnings.append({"line": line, "message": f"{cid}: số bị lặp, đặt mã {cid}_{n}"})
        return f"{cid}_{n}"

    def group_items(self, items):
        """Khoản đứng riêng; điểm/tiết/gạch đầu dòng liên tiếp gộp tới max_words."""
        groups, size = [], 0
        for item in items:
            words = sum(count_words(l.text) for l in item.lines)
            if (groups and item.kind != "khoan" and groups[-1][-1].kind == item.kind
                    and size + words <= self.max_words):
                groups[-1].append(item)
                size += words
            else:
                groups.append([item])
                size = words
        if len(groups) == 1 and len(items) > 1:  # tránh một con gần trùng với cha
            half = (len(items) + 1) // 2
            groups = [items[:half], items[half:]]
        return groups

    def split_text(self, chunk, path, lines, leads):
        """Không còn cấu trúc: tách theo dòng, rồi theo câu. Bảng tách theo hàng."""
        atoms, table_head = [], {}
        for i, l in enumerate(lines):
            if not l.text.strip():
                continue
            if l.text.lstrip().startswith("|"):
                in_table = i > 0 and lines[i - 1].text.lstrip().startswith("|")
                if not in_table:
                    head = [x for x in lines[i:i + 2] if x.text.lstrip().startswith("|")]
                table_head[len(atoms)] = (head, l.no)
                atoms.append(l)
            elif count_words(l.text) <= self.max_words:
                atoms.append(l)
            else:
                atoms += [Line(l.no, s) for s in split_sentences(l.text)]
        if len(atoms) < 2:
            return []
        groups, size = [], 0
        for i, a in enumerate(atoms):
            words = count_words(a.text)
            if groups and size + words <= self.max_words:
                groups[-1].append(i)
                size += words
            else:
                groups.append([i])
                size = words
        children = []
        for n, group in enumerate(groups, 1):
            extra = []
            if group[0] in table_head:
                head, no = table_head[group[0]]
                if no > head[-1].no:  # nhóm bắt đầu giữa bảng: nhắc lại hàng tiêu đề
                    extra = [to_text(head)]
            part = [atoms[i] for i in group]
            c = self.add(f"{chunk['chunk_id']}__X{n:02d}", "part", path + [step("part", str(n))],
                         join_atoms(part), chunk["chunk_id"], leads + extra,
                         part[0].no, part[-1].no)
            if c["word_count"] > self.max_words:
                self.warnings.append({"line": part[0].no, "message":
                    f"{c['chunk_id']}: một câu dài {c['word_count']} từ, giữ nguyên"})
            children.append(c)
        return children

    def add(self, cid, level, path, text, parent, leads, start, end):
        if cid in self.ids:
            raise DocumentError(
                f"trùng chunk_id {cid} (dòng {self.ids[cid]} và dòng {start})")
        self.ids[cid] = start
        meta = self.doc.metadata
        chunk = {
            "chunk_id": cid, "level": level, "is_leaf": True, "parent_id": parent,
            "child_ids": [], "prev_id": None, "next_id": None,
            "ref_path": path, "citation": self.citation(path), "numbering": self.numbering,
            "text": text, "lead_text": "", "embed_text": self.embed_text(path, leads, text),
            "word_count": count_words(text),
            "source": {"file": self.source_name, "start_line": start, "end_line": end},
            "file_metadata": meta,
        }
        self.chunks.append(chunk)
        return chunk

    # --- chuỗi hiển thị --------------------------------------------------

    def citation(self, path):
        meta, title = self.doc.metadata, short_title(self.doc.metadata)
        number = str(meta.get("so_hieu") or "")
        if number and number not in title and self.numbering == "official":
            title += f" ({number})"
        steps = []
        for p in path:
            name = NAMES.get(p["type"], "")
            steps.append(p["title"] if p["type"] == "section" else f"{name} {p['number']}".strip())
        text = f"{title}, {' > '.join(steps)}"
        return f"{text} {INTERNAL_NOTE}" if self.numbering == "internal" else text

    def embed_text(self, path, leads, text):
        heads = [short_title(self.doc.metadata)]
        for p in path:
            if p["type"] == "section":
                heads.append(p["title"])
            elif p["type"] in ("chuong", "muc", "dieu"):
                heads.append(f"{NAMES[p['type']]} {p['number']}. {p['title']}".rstrip(". "))
        return "\n".join([" > ".join(heads), *leads, text])

    @staticmethod
    def link(chunks):
        for a, b in zip(chunks, chunks[1:]):
            a["next_id"], b["prev_id"] = b["chunk_id"], a["chunk_id"]


def step(kind, number="", title=""):
    return {"type": kind, "number": number, "title": title}


def is_heading(text):
    """Câu dẫn "...:" hoặc tên mục ngắn như "d) Phụ cấp công tác": là ngữ cảnh của các mục con."""
    text = text.rstrip().rstrip("*").rstrip()
    return text.endswith(":") or (count_words(text) <= 20 and not text.endswith((".", ";", ",")))


def strip_blank(lines):
    a, b = 0, len(lines)
    while a < b and not lines[a].text.strip():
        a += 1
    while b > a and not lines[b - 1].text.strip():
        b -= 1
    return lines[a:b]


def join_atoms(atoms):
    out = atoms[0].text.strip()
    for prev, cur in zip(atoms, atoms[1:]):
        out += (" " if prev.no == cur.no else "\n") + cur.text.strip()
    return out
