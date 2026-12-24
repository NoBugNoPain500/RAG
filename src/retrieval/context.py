"""Ghép ngữ cảnh theo ngân sách ký tự: phần quan trọng vào trước, không vừa thì bỏ cả mục."""
RULES = """## Quy tắc khi trả lời
- Ngày áp dụng: {day:%d/%m/%Y}. Dùng văn bản còn hiệu lực vào ngày này. Điều khoản ghi ĐÃ HẾT HIỆU LỰC hoặc CHƯA CÓ HIỆU LỰC chỉ để tham khảo; nếu phải dùng thì nói rõ tình trạng đó.
- Luật và nội quy công ty ghi khác nhau: nêu cả hai. Nội quy có lợi hơn cho người lao động thì áp dụng nội quy. Nội quy kém có lợi hơn thì cảnh báo và trả lời theo luật, vì nội quy không được trái luật.
- Điều khoản ghi là chưa có trong dữ liệu: nói rõ chưa có, không tự đoán nội dung."""
MAX_MISSING = 5


def _fill(title, items, room):
    """Đưa lần lượt các mục còn vừa. Trả về (đoạn chữ, số mục đã đưa)."""
    out, used = [], len(title) + 2
    for item in items:
        if used + len(item) + 1 <= room:
            out.append(item)
            used += len(item) + 1
    return ("\n" + title + "\n" + "\n".join(out) if out else ""), len(out)


def _fact(f):
    line = "- " + (f["description"] or f"{f['source']} {f['type']} {f['target']}")
    line += "".join(f"; {k}: {f[v]}" for k, v in (("giá trị", "value"), ("điều kiện", "condition")) if f[v])
    line += f" [{f['citation']}]"
    for o in f["others"]:
        line += f"\n  NGUỒN KHÁC GHI: {o['value']}" + (f" khi {o['condition']}" if o["condition"] else "") + f" [{o['citation']}]"
    return line


def assemble(chunks, facts, missing, communities, note, day, budget):
    text = RULES.format(day=day)
    if missing:
        text += "\n\n## Được dẫn chiếu nhưng chưa có trong dữ liệu\n" + "\n".join(
            f"- {m['label']}, {m['name'] or 'văn bản'} ({m['document']}): {m['reason']}" for m in missing[:MAX_MISSING])
    left = budget - len(text)
    if communities:
        items = [f"### {c['title']}\n{c['summary']}\n" + "\n".join(f"- {x}" for x in c["findings"]) for c in communities]
        part, _ = _fill("## Tổng quan theo chủ đề (bản tóm tắt, không phải căn cứ pháp lý)", items, left // 2)
        text += "\n" + part
        left -= len(part)

    def show(n, c):
        status = note(c["document_id"])
        return f"\n[{n}] {c['citation']}" + (f" ({status})" if status else "") + f"\n{c['embed_text']}"

    # Chừa chỗ cho quan hệ; phần thừa của điều khoản sẽ dồn sang quan hệ.
    part, _ = _fill("## Điều khoản", [show(n, c) for n, c in enumerate(chunks, 1)], left * 4 // 5)
    text += "\n" + part
    left -= len(part)
    part, _ = _fill("## Quan hệ", [_fact(f) for f in facts], min(left, budget // 4))
    return text + "\n" + part
