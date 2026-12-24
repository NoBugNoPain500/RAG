"""Văn bản nào còn hiệu lực vào một ngày, tính từ metadata chứ không tin trường status."""
from datetime import date


def _day(text):
    try:
        return date.fromisoformat(str(text)[:10])
    except ValueError:
        return None


class Validity:
    def __init__(self, documents):
        """documents: {document_id: metadata}"""
        self.start = {d: _day(m.get("effective_date")) for d, m in documents.items()}
        self.end = {d: _day(m.get("superseded_date")) for d, m in documents.items()}
        self.successor = {d: m["superseded_by"] for d, m in documents.items() if m.get("superseded_by") in documents}
        for new, m in documents.items():
            old, start = m.get("replaces"), self.start[new]
            if isinstance(old, str) and old in documents and start:
                self.successor.setdefault(old, new)
                self.end[old] = min(self.end[old] or start, start)

    def note(self, document_id, day):
        """Rỗng nếu đang có hiệu lực, ngược lại là lời giải thích."""
        start, end = self.start.get(document_id), self.end.get(document_id)
        if start and day < start:
            return f"CHƯA CÓ HIỆU LỰC, áp dụng từ {start:%d/%m/%Y}"
        if end and day >= end:
            return f"ĐÃ HẾT HIỆU LỰC từ {end:%d/%m/%Y}"
        return ""
