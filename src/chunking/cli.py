"""Chạy chunking: python -m chunking.cli [--input DIR] [--output DIR] [--max-words N]"""
import argparse
import json
import sys
from pathlib import Path

from .chunker import Chunker
from .parser import DocumentError, parse_document
from .report import write_document_page, write_index
from .validate import validate

ROOT = Path(__file__).resolve().parents[2]
# Mức lớn nhất đã đo mà không chunk nào vượt 512 token của multilingual-e5-small.
DEFAULT_MAX_WORDS = 260


def chunk_text(text, source_name, max_words):
    """Trả về (document, chunks, warnings, checks) cho nội dung một file."""
    doc = parse_document(text)
    chunker = Chunker(doc, source_name, max_words)
    chunks = chunker.run()
    checks = validate(chunks, doc.source_lines, doc.body_start, max_words, chunker.warnings)
    return doc, chunks, chunker.warnings, checks


def run(input_dir, output_dir, max_words):
    chunk_dir, review_dir = output_dir / "chunks", output_dir / "review"
    chunk_dir.mkdir(parents=True, exist_ok=True)
    review_dir.mkdir(parents=True, exist_ok=True)
    results, seen = [], {}

    for path in sorted(input_dir.glob("*.md")):
        try:
            doc, chunks, warnings, checks = chunk_text(
                path.read_text(encoding="utf-8-sig"), path.name, max_words)
            doc_id = doc.metadata["document_id"]
            if doc_id in seen:
                raise DocumentError(f"document_id {doc_id} đã dùng ở file {seen[doc_id]}")
        except (DocumentError, UnicodeDecodeError) as exc:
            results.append({"file": path.name, "ok": False, "error": str(exc)})
            continue
        seen[doc_id] = path.name
        ok = all(c["ok"] for c in checks)
        out = chunk_dir / f"{doc_id}.jsonl"
        if ok:
            out.write_text("".join(json.dumps(c, ensure_ascii=False, default=str) + "\n"
                                   for c in chunks), encoding="utf-8")
        else:
            out.unlink(missing_ok=True)  # không để lại kết quả cũ của file đang lỗi
        # Trang kiểm tra vẫn được ghi khi có lỗi, để xem lỗi ở đâu.
        write_document_page(review_dir / f"{doc_id}.html", doc, chunks, warnings, checks,
                            path.name, max_words)
        leaves = [c["word_count"] for c in chunks if c["is_leaf"]]
        results.append({
            "file": path.name, "ok": ok, "page": f"{doc_id}.html", "doc_id": doc_id,
            "articles": sum(c["level"] == "dieu" for c in chunks), "chunks": len(chunks),
            "leaves": len(leaves), "median": sorted(leaves)[len(leaves) // 2] if leaves else 0,
            "max": max(leaves, default=0), "warnings": len(warnings),
            "failed": [c["name"] for c in checks if not c["ok"]],
        })
    write_index(review_dir / "index.html", results, max_words)
    return results


def main(argv=None):
    parser = argparse.ArgumentParser(description="Tách tài liệu luật markdown thành chunk")
    parser.add_argument("--input", type=Path, default=ROOT / "data")
    parser.add_argument("--output", type=Path, default=ROOT / "output")
    parser.add_argument("--max-words", type=int, default=DEFAULT_MAX_WORDS)
    args = parser.parse_args(argv)
    if args.max_words < 1:
        parser.error("--max-words phải lớn hơn 0")

    results = run(args.input, args.output, args.max_words)
    if not results:
        print(f"Không có file .md nào trong {args.input}", file=sys.stderr)
        return 1
    for r in results:
        if r.get("error"):
            print(f"LỖI  {r['file']}: {r['error']}", file=sys.stderr)
        elif not r["ok"]:
            print(f"LỖI  {r['file']}: không đạt: {'; '.join(r['failed'])}", file=sys.stderr)
        else:
            print(f"ĐẠT  {r['file']}: {r['articles']} Điều, {r['chunks']} chunk "
                  f"({r['leaves']} lá), {r['warnings']} cảnh báo")
    print(f"\nMở để kiểm tra: {(args.output / 'review' / 'index.html').resolve()}")
    return 0 if all(r["ok"] for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
