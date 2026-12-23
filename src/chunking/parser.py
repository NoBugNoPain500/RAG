"""Đọc file markdown luật thành cây: Chương > Mục > Điều > Khoản > Điểm > Tiết."""
import re
from dataclasses import dataclass, field

import yaml

HEADER = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
# Chương có thể đứng sau một nhãn: "TÓM TẮT (...). CHƯƠNG I. ..."
CHUONG = re.compile(r"(?:^|\.\s+)CHƯƠNG\s+([IVXLCDM]+|\d+)\b\.?\s*(.*)$", re.I)
MUC = re.compile(r"^Mục\s+(\d+|[IVXLCDM]+)\b\.?\s*(.*)$", re.I)
DIEU = re.compile(r"^Điều\s+(\d+[a-zđ]?)\s*\.\s*(.*)$", re.I)

# Khoản viết thành header: "#### Khoản 3. Nghỉ ốm". Dòng nội dung ngay sau là đầu khoản.
KHOAN_HEADER = re.compile(r"^Khoản\s+(\d+[a-zđ]?)\b\.?\s*(.*)$", re.I)

KHOAN = re.compile(r"^(\d+[a-zđ]?)\.\s+(.*)$")
BULLET = re.compile(r"^(\s*)(?:[-*+]|\d+\.)\s+(.*)$")
DIEM = re.compile(r"^\**([a-zđ])\)")
DIEM_WORD = re.compile(r"^\**Điểm\s+([a-zđ](?:\s*,\s*[a-zđ])*)\s*:", re.I)
TIET = re.compile(r"^\**([ivx]+)\.\s")

# Dòng trông như mốc cấu trúc nhưng không đúng định dạng được hỗ trợ.
SUSPECT = re.compile(
    r"^\s*(?:\**Điều\s+\d+[a-zđ]?\s*\.|\*\*\d+\.|\d+\)\s|[a-zđ]\)\s)", re.I
)

RANK = {"chuong": 1, "muc": 2, "dieu": 3}


class DocumentError(Exception):
    """Lỗi khiến cả file không được xuất kết quả."""


@dataclass
class Line:
    no: int  # số dòng trong file gốc, tính từ 1
    text: str
    khoan: tuple = ()  # (số, tiêu đề) nếu ngay trên dòng này là header "Khoản N"


@dataclass
class Item:
    """Một khoản, điểm, tiết hoặc gạch đầu dòng không nhãn."""

    kind: str  # khoan | diem | tiet | part
    labels: list
    title: str
    lines: list
    lead: list = field(default_factory=list)
    items: list = field(default_factory=list)
    tail: list = field(default_factory=list)
    unnumbered: bool = False  # số khoản chỉ có trong header, không có trong nội dung


@dataclass
class Section:
    """Một Điều, hoặc một mục có nội dung nhưng không thuộc Điều nào."""

    kind: str  # dieu | section
    number: str
    title: str
    header_line: int
    path: list  # các header bao ngoài: {type, number, title, header}
    lines: list
    lead: list = field(default_factory=list)
    items: list = field(default_factory=list)
    tail: list = field(default_factory=list)


@dataclass
class Document:
    metadata: dict
    source_lines: list
    body_start: int  # dòng đầu tiên sau front matter
    sections: list
    warnings: list


def split_front_matter(text):
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        raise DocumentError("thiếu front matter YAML ở đầu file")
    end = next((i for i, l in enumerate(lines[1:], 1) if l.strip() == "---"), None)
    if end is None:
        raise DocumentError("front matter không có dòng '---' kết thúc")
    try:
        metadata = yaml.safe_load("\n".join(lines[1:end]))
    except yaml.YAMLError as exc:
        raise DocumentError(f"front matter không phải YAML hợp lệ: {exc}") from exc
    if not isinstance(metadata, dict) or not metadata.get("document_id"):
        raise DocumentError("front matter thiếu document_id")
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", str(metadata["document_id"])):
        raise DocumentError("document_id chỉ được gồm chữ không dấu, số và _ . -")
    return metadata, lines, end + 2


def classify_header(text):
    for kind, pattern in (("dieu", DIEU), ("muc", MUC)):
        m = pattern.match(text)
        if m:
            return kind, m[1], m[2]
    m = CHUONG.search(text)
    if m:
        return "chuong", m[1].upper(), m[2]
    return "section", "", text


def bold_title(text):
    """Lấy phần in đậm mở đầu làm tiêu đề, ví dụ '**Nghỉ ốm:** ...'."""
    m = re.match(r"\*\*(.+?)\*\*", text)
    return m[1].rstrip(" :.") if m else ""


def make_item(lines, is_khoan):
    unnumbered, title = False, ""
    if is_khoan:
        m = KHOAN.match(lines[0].text)
        number, title = lines[0].khoan or (m[1], "")
        unnumbered = not m or m[1] != number
        kind, labels, content = "khoan", [number], lines[0].text if unnumbered else m[2]
    else:
        content = BULLET.match(lines[0].text)[2]
        if m := DIEM.match(content):
            kind, labels = "diem", [m[1]]
        elif m := DIEM_WORD.match(content):
            kind, labels = "diem", re.split(r"\s*,\s*", m[1])
        elif m := TIET.match(content):
            kind, labels = "tiet", [m[1]]
        else:
            kind, labels = "part", []
        content = content[m.end():].strip() if m else content
    item = Item(kind, labels, title or bold_title(content), lines, unnumbered=unnumbered)
    if unnumbered and BULLET.match(lines[0].text):  # khoản mở đầu ngay bằng danh sách
        item.lead, item.items, item.tail = split_items(lines)
        return item
    lead, item.items, item.tail = split_items(lines[1:])
    item.lead = [lines[0]] + lead
    return item


def bullet_kind(content):
    if DIEM.match(content) or DIEM_WORD.match(content):
        return "diem"
    return "tiet" if TIET.match(content) else "part"


def bullet_starts(bullets):
    """Dòng mở đầu các mục cùng cấp. Có văn bản viết "a)" và "i." cùng mức thụt lề:
    khi đó tiết và gạch đầu dòng đứng sau một điểm (hoặc tiết) là nội dung của mục đó."""
    indent = min(n for _, n, _ in bullets)
    labelled = {k for _, n, k in bullets if n == indent and k != "part"}
    order, top, starts = {"diem": 0, "tiet": 1, "part": 2}, 2, []
    for i, n, kind in bullets:
        if (n == indent or kind in labelled) and order[kind] <= top:
            top = order[kind]
            starts.append(i)
    return starts


def split_items(lines, allow_khoan=False):
    """Tách các dòng thành (phần mở đầu, danh sách mục con, phần cuối)."""
    khoans = []
    if allow_khoan:
        # Có header "Khoản N" thì chỉ theo header: "1." khác là văn bản trích dẫn hoặc biểu mẫu.
        khoans = ([i for i, l in enumerate(lines) if l.khoan]
                  or [i for i, l in enumerate(lines) if KHOAN.match(l.text)])
    is_khoan = bool(khoans)
    if is_khoan:
        starts = khoans
    else:
        bullets = [(i, BULLET.match(l.text)) for i, l in enumerate(lines)]
        bullets = [(i, len(m[1]), bullet_kind(m[2])) for i, m in bullets if m]
        if not bullets:
            return lines, [], []
        starts = bullet_starts(bullets)

    # Phần cuối: đoạn văn không thụt lề, đứng sau dòng trống, sau mục con cuối.
    end = len(lines)
    for i in range(starts[-1] + 1, len(lines)):
        text = lines[i].text
        if (text.strip() and not text[0].isspace() and not BULLET.match(text)
                and not lines[i - 1].text.strip()):
            end = i
            break
    bounds = starts + [end]
    items = [make_item(lines[a:b], is_khoan) for a, b in zip(bounds, bounds[1:])]
    return lines[: starts[0]], items, lines[end:]


def parse_document(text):
    metadata, source, body_start = split_front_matter(text)
    warnings, sections, stack = [], [], []
    current, khoan = None, ()

    for no, raw in enumerate(source[body_start - 1:], body_start):
        m = HEADER.match(raw)
        if not m:
            if current is None:
                if not raw.strip():
                    continue
                current = Section("section", "", "Phần đầu tài liệu", no, [], [])
                sections.append(current)
            if khoan and raw.strip():
                current.lines.append(Line(no, raw, khoan))
                khoan = ()
            else:
                current.lines.append(Line(no, raw))
            if SUSPECT.match(raw):
                warnings.append({"line": no, "message":
                    f"dòng giống mốc Điều/Khoản/Điểm nhưng sai định dạng: {raw.strip()[:70]}"})
            continue
        level, header = len(m[1]), m[2]
        if khoan:
            warnings.append({"line": no, "message": f"header Khoản {khoan[0]} không có nội dung"})
            khoan = ()
        if current is not None and (k := KHOAN_HEADER.match(header)):
            khoan = (k[1], k[2])
            continue
        kind, number, title = classify_header(header)
        while stack and (
            stack[-1]["level"] >= level
            or (kind in RANK and stack[-1]["type"] in RANK
                and RANK[stack[-1]["type"]] >= RANK[kind])
        ):
            stack.pop()
        # Tiêu đề cấp 1 là tên văn bản, đã có trong metadata nên không vào đường dẫn.
        path = [s for s in stack if s["level"] > 1]
        if kind == "section" and level > 1:
            warnings.append({"line": no, "message":
                f"header không phải Chương/Mục/Điều, xử lý như mục riêng: {header[:70]}"})
        current = Section("dieu" if kind == "dieu" else "section",
                          number if kind == "dieu" else "", title if kind == "dieu" else header,
                          no, path, [])
        sections.append(current)
        stack.append({"type": kind, "number": number, "title": title,
                      "header": header, "level": level})

    # Chương/Mục không có nội dung trực tiếp thì không tạo mục. Điều rỗng vẫn giữ để báo lỗi.
    kept = []
    for s in sections:
        if any(l.text.strip() for l in s.lines):
            s.lead, s.items, s.tail = split_items(s.lines, allow_khoan=True)
            kept.append(s)
        elif s.kind == "dieu":
            warnings.append({"line": s.header_line, "message": f"Điều {s.number} không có nội dung"})
            kept.append(s)
    check_numbering(kept, warnings)
    warnings.sort(key=lambda w: w["line"])
    return Document(metadata, source, body_start, kept, warnings)


def check_numbering(sections, warnings):
    previous = None
    for s in sections:
        if s.kind == "dieu":
            n = int(re.match(r"\d+", s.number)[0])
            if previous is not None and n not in (previous, previous + 1):
                warnings.append({"line": s.header_line, "message":
                    f"số Điều nhảy từ {previous} sang {n}"})
            previous = n
        last = 0
        for item in s.items:
            if item.kind != "khoan":
                continue
            n = int(re.match(r"\d+", item.labels[0])[0])
            suffixed = not item.labels[0].isdigit()
            if n != last + 1 and not (suffixed and n == last):
                where = f"Điều {s.number}" if s.number else s.title[:40]
                warnings.append({"line": item.lines[0].no, "message":
                    f"số khoản nhảy hoặc lặp trong {where}: {last} rồi {item.labels[0]}"})
            last = n
