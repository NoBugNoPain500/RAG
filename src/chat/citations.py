"""Đối chiếu các điều luật mà LLM dẫn trong câu trả lời với ngữ cảnh đã đưa cho nó.

Chỉ dùng code, không gọi LLM. Kiểm tra tới mức "Điều mấy, văn bản nào". Không kiểm tra số khoản, và không
kiểm tra câu trả lời có diễn giải đúng nội dung điều đó hay không.
Chỗ nào không chắc thì cho qua: báo sai oan nhiều lần sẽ khiến người dùng bỏ qua cả cảnh báo đúng.
"""
import re
import unicodedata
from dataclasses import dataclass, field

ANY = ""  # không rõ văn bản nào
COMPANY = "nội quy"
_ARTICLE = re.compile(r"\bđiều\s+(\d+[a-z]?)\b")
# Số hiệu phải có đuôi chữ (45/2019/QH14) hoặc đứng sau tên loại văn bản (Nghị định 12/2022), để không nhầm với ngày tháng.
_NUMBER = re.compile(r"(?<![\d/])(\d{1,3}/\d{4})/[a-zđ]"
                     r"|\b(?:nghị định|nđ|thông tư|bộ luật|luật)\s+(?:số\s+)?(\d{1,3}/\d{4})(?![\d/])")
_NAMES = {
    "bộ luật lao động": re.compile(r"\bbộ luật lao động\b|\bbllđ\b|\bblld\b"),
    "luật an toàn, vệ sinh lao động": re.compile(r"\bluật an toàn,? vệ sinh lao động\b|\bluật atvslđ\b"),
    "luật bảo hiểm xã hội": re.compile(r"\bluật bảo hiểm xã hội\b|\bluật bhxh\b"),
    # "Nội quy lao động" thường là khái niệm chung trong luật, không phải văn bản của công ty.
    COMPANY: re.compile(r"\bnội quy\b(?! lao động)"),
}
_SECTIONS = {"## Điều khoản": "clauses", "## Quan hệ": "facts",
             "## Được dẫn chiếu nhưng chưa có trong dữ liệu": "absent"}
_OTHER_SECTIONS = ("## Quy tắc khi trả lời", "## Tổng quan theo chủ đề")
_HEADER = re.compile(r"\[\d+\] (.+)")
_STATUS = re.compile(r"\s*\(((?:ĐÃ HẾT|CHƯA CÓ) HIỆU LỰC[^()]*)\)$")
_CITATION = re.compile(r"\[([^\[\]]+)\]\s*$")
_DENIAL = re.compile(r"chưa có (?:dữ liệu|trong|nội dung|thông tin)|không có (?:trong|dữ liệu)|không tìm thấy|chưa được nạp")
_SAYS_EXPIRED = re.compile(r"hết hiệu lực|không còn hiệu lực|bị thay thế|được thay thế")
_SAYS_FUTURE = re.compile(r"chưa có hiệu lực|có hiệu lực từ|áp dụng từ|kể từ|từ (?:ngày )?\d")


def _lower(text):
    return unicodedata.normalize("NFC", text).lower()


def _articles(text):
    return [m[1].lstrip("0") for m in _ARTICLE.finditer(text)]


def _numbers(text):
    return {m[1] or m[2] for m in _NUMBER.finditer(text)}


def _documents(text):
    """Các văn bản được nhắc tới trong một đoạn chữ thường."""
    return _numbers(text) | {name for name, pattern in _NAMES.items() if pattern.search(text)}


def _header_documents(text):
    """Văn bản của chính điều khoản này. Tên chỉ tính khi đứng đầu: nghị định hướng dẫn cũng nhắc tên luật."""
    text = re.sub(r"^cơ sở dữ liệu\s+", "", text)
    return _numbers(text) | {name for name, pattern in _NAMES.items() if pattern.match(text)}


@dataclass
class Evidence:
    pairs: set = field(default_factory=set)      # {(văn bản, số điều)} có trong ngữ cảnh
    absent: set = field(default_factory=set)     # được nhắc tới nhưng không có nội dung
    statuses: dict = field(default_factory=dict)  # {văn bản: {tình trạng hiệu lực}}

    def add(self, documents, articles):
        for a in articles:
            self.pairs.add((ANY, a))
            self.pairs.update((d, a) for d in documents)


@dataclass(frozen=True)
class Check:
    wrong: tuple       # các trích dẫn không có trong ngữ cảnh
    supported: frozenset
    notes: tuple       # văn bản không còn hoặc chưa có hiệu lực mà câu trả lời chưa nói rõ


def read_evidence(context, question=""):
    """context: đoạn chữ do retrieval.context.assemble tạo ra."""
    out, section, owners = Evidence(), None, set()
    for line in context.splitlines():
        if line.startswith("## "):
            known = next((name for title, name in _SECTIONS.items() if line.startswith(title)), None)
            # Nội dung điều khoản cũng có thể có dòng "## ", đừng coi đó là mục mới.
            if known or line.startswith(_OTHER_SECTIONS):
                section, owners = known, set()
                continue
        if section == "clauses":
            header = _HEADER.fullmatch(line)
            if header:
                citation, status = header[1], ""
                found = _STATUS.search(citation)
                if found:
                    citation, status = citation[:found.start()], found[1]
                citation = _lower(citation)
                owners = _header_documents(citation)
                out.add(owners, _articles(citation))
                for d in owners:
                    out.statuses.setdefault(d, set()).add(status)
            else:
                # Điều khoản dẫn sang điều khác thì câu trả lời được phép nhắc lại.
                text = _lower(line)
                out.add(owners | (_documents(text) - {COMPANY}), _articles(text))
        elif section == "facts":
            found = _CITATION.search(line)
            if found:
                citation = _lower(found[1])
                out.add(_header_documents(citation), _articles(citation))
        elif section == "absent":
            out.absent.update(_articles(_lower(line)))
    out.absent.update(_articles(_lower(question)))
    return out


def check(answer, evidence, trusted=frozenset()):
    """trusted: các cặp (văn bản, điều) đã đối chiếu đúng ở những lượt trước."""
    pairs = evidence.pairs | trusted
    wrong, supported, used = [], set(), set()
    for segment in re.split(r"[\n;]", unicodedata.normalize("NFC", answer)):
        text = segment.lower()
        documents = _documents(text)
        for article in _articles(text):
            good = {(d, article) for d in documents or {ANY}} & pairs
            if good:
                supported |= good
                used.update(d for d, _ in good)
            elif not (article in evidence.absent and _DENIAL.search(text)):
                name = ", ".join(sorted(documents))
                wrong.append(f"Điều {article}" + (f" ({name})" if name else ""))
    return Check(tuple(dict.fromkeys(wrong)), frozenset(supported), _validity_notes(answer, evidence, used))


def _validity_notes(answer, evidence, used):
    text, notes = _lower(answer), {}
    # Số hiệu xếp trước tên để lời nhắc chỉ đúng văn bản.
    for d in sorted(used, key=lambda d: (not d[:1].isdigit(), d)):
        statuses = evidence.statuses.get(d, set())
        if len(statuses) != 1:  # cùng tên mà có cả bản cũ lẫn bản mới thì không kết luận
            continue
        status = next(iter(statuses))
        said = _SAYS_EXPIRED if status.startswith("ĐÃ HẾT") else _SAYS_FUTURE
        if status and not said.search(text):
            notes.setdefault(status, f"văn bản {d} {status[0].lower()}{status[1:].replace('HIỆU LỰC', 'hiệu lực')}"
                             .replace("đÃ HẾT", "đã hết").replace("cHƯA CÓ", "chưa có"))
    return tuple(notes.values())


def warning(result):
    """Lời nhắc gắn dưới câu trả lời; rỗng khi không có gì phải nhắc."""
    out = []
    if result.wrong:
        out.append("Chưa đối chiếu được trích dẫn: " + "; ".join(result.wrong)
                   + ". Hãy kiểm tra lại văn bản gốc trước khi dùng.")
    if result.notes:
        out.append("Lưu ý hiệu lực: " + "; ".join(result.notes) + ".")
    return "".join(f"\n\n⚠️ {line}" for line in out)
