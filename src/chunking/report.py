"""Ghi trang HTML để người đọc đối chiếu file gốc với các chunk."""
import json
from html import escape
from pathlib import Path

HERE = Path(__file__).parent
CSS = (HERE / "review.css").read_text(encoding="utf-8")
JS = (HERE / "review.js").read_text(encoding="utf-8")


def page(title, body):
    return (f'<!DOCTYPE html><html lang="vi"><head><meta charset="utf-8">'
            f'<meta name="viewport" content="width=device-width,initial-scale=1">'
            f"<title>{escape(title)}</title><style>{CSS}</style></head><body>{body}</body></html>")


def write_document_page(path, doc, chunks, warnings, checks, source_name, max_words):
    data = {
        "source": doc.source_lines, "bodyStart": doc.body_start, "maxWords": max_words,
        "chunks": [{k: v for k, v in c.items() if k != "file_metadata"} for c in chunks],
        "metadata": doc.metadata, "warnings": warnings, "checks": checks,
    }
    blob = json.dumps(data, ensure_ascii=False, default=str).replace("<", "\\u003c")
    body = f"""
<header><a href="index.html">← Tất cả file</a><h1>{escape(source_name)}</h1>
<div id="stats"></div></header>
<details id="quality"><summary></summary><div></div></details>
<main>
<section aria-label="File gốc"><div class="bar"><h2>Đầu vào: file gốc</h2></div>
<div id="source" class="pane" tabindex="0"></div></section>
<section aria-label="Chunk"><div class="bar"><h2>Đầu ra: chunk</h2>
<input id="q" type="search" placeholder="Tìm mã hoặc nội dung" aria-label="Tìm chunk">
<select id="show" aria-label="Lọc chunk"><option value="all">Tất cả chunk</option>
<option value="leaf">Chỉ chunk lá</option><option value="parent">Chỉ chunk cha</option>
<option value="short">Lá dưới 20 từ</option><option value="long">Lá trên 80% giới hạn</option></select>
<span id="count" role="status"></span></div>
<div id="chunks" class="pane" tabindex="0"></div></section>
</main>
<script id="data" type="application/json">{blob}</script><script>{JS}</script>"""
    path.write_text(page(source_name, body), encoding="utf-8")


def write_index(path, results, max_words):
    rows = []
    for r in results:
        if r.get("error"):
            rows.append(f'<tr><td>{escape(r["file"])}</td><td class="bad">Lỗi</td>'
                        f'<td colspan="6">{escape(r["error"])}</td></tr>')
            continue
        status = ('<td class="good">Đạt</td>' if r["ok"] else
                  f'<td class="bad">Không đạt: {escape("; ".join(r["failed"]))}</td>')
        cells = "".join(f"<td class=num>{r[k]}</td>" for k in
                        ("articles", "chunks", "leaves", "median", "max", "warnings"))
        rows.append(f'<tr><td><a href="{escape(r["page"])}">{escape(r["file"])}</a></td>'
                    f"{status}{cells}</tr>")
    body = f"""<div class="index"><h1>Kiểm tra kết quả chunking</h1>
<p>Giới hạn {max_words} từ mỗi chunk lá. Bấm tên file để đối chiếu file gốc với các chunk.</p>
<div class="scroll"><table><thead><tr><th>File</th><th>Kiểm tra tự động</th><th>Số Điều</th>
<th>Tổng chunk</th><th>Chunk lá</th><th>Trung vị (từ)</th><th>Dài nhất (từ)</th><th>Cảnh báo</th>
</tr></thead><tbody>{''.join(rows)}</tbody></table></div></div>"""
    path.write_text(page("Kiểm tra chunking", body), encoding="utf-8")
