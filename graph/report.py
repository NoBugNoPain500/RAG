"""Báo cáo để người đọc kiểm tra chất lượng graph sau mỗi lần dựng."""
from collections import Counter

LIMIT = 40


def write_report(path, data):
    chunks, entities, facts = data["chunks"], data["entities"], data["facts"]
    name = lambda i: entities[i]["name"]
    out = ["# Báo cáo dựng graph", "",
           "| Thành phần | Số lượng |", "|---|---|",
           f"| Chunk đã trích xuất | {len(data['extractions'])} / {data['leaf_count']} |",
           f"| Thực thể | {len(entities)} |", f"| Fact (quan hệ kèm nguồn) | {len(facts)} |",
           f"| Cạnh giữa thực thể | {len(data['edges'])} |",
           f"| Dẫn chiếu giữa các chunk | {len(data['references'])} |",
           f"| Community có báo cáo | {len(data['communities'])} |", ""]

    def section(title, note, rows):
        rows = list(rows)
        out.extend([f"## {title} ({len(rows)})", "", note, ""])
        out.extend(f"- {r}" for r in rows[:LIMIT])
        if len(rows) > LIMIT:
            out.append(f"- … và {len(rows) - LIMIT} mục nữa")
        out.append("")

    section("Lỗi khi gọi LLM", "Chạy lại graph.build để làm tiếp.", data["errors"])
    section("Cùng quan hệ nhưng khác giá trị",
            "Có thể là mâu thuẫn thật, hoặc chỉ khác điều kiện áp dụng. Graph giữ cả hai; "
            "khi trả lời thì ưu tiên theo source_priority trong ontology.yaml.",
            (f"**{name(fs[0]['source'])} –{fs[0]['type']}→ {name(fs[0]['target'])}**: " + "; ".join(
                f"\"{f['value']}\"{' khi ' + f['condition'] if f['condition'] else ''} (`{f['chunk_id']}`)" for f in fs)
             for fs in data["value_conflicts"]))
    section("Các tên đã được gộp", "Gộp sai thì thêm cặp đó vào never_merge trong ontology.yaml.",
            (f"**{e['name']}** ← {', '.join(e['aliases'])}" for e in entities.values() if e["aliases"]))
    section("Từ chối gộp", "LLM cho là giống nhưng luật chặn không cho gộp.",
            (f"{r['a']} / {r['b']}: {r['why']}" for r in data["refused"]))
    section("Thực thể có nhiều loại khác nhau giữa các chunk", "Chọn loại được nhiều chunk đồng ý nhất.",
            (f"{t['name']}: chọn {t['chosen']}, phiếu {t['votes']}" for t in data["type_conflicts"]))
    section("Quan hệ được chỉnh hoặc đáng ngờ", "",
            (f"`{n['chunk_id']}` {n['what']}: {n['why']}" for n in data["notes"]))
    section("Bị loại", "Thực thể hoặc quan hệ LLM trả về nhưng không qua kiểm tra.",
            [f"{n} lần: {why}" for why, n in Counter(d["why"] for d in data["dropped"]).most_common()]
            + [f"`{d['chunk_id']}` {d['what']}: {d['why']}" for d in data["dropped"]])
    section("Hub", "Xuất hiện ở quá nhiều chunk nên không dùng để chia cụm.",
            (f"{e['name']} ({e['chunk_count']} chunk)" for e in entities.values() if e["is_hub"]))
    by_document = {}
    for m in data["missing"].values():
        by_document.setdefault(m["document"], []).append(m)
    section("Văn bản và điều khoản còn thiếu",
            "Xếp theo mức cần thiết. Thêm văn bản vào data/ rồi chạy lại, dẫn chiếu sẽ tự nối.",
            (f"**{ms[0]['document_name'] or doc}** ({doc}), {len(ms)} mục, {ms[0]['reason']}: "
             + ", ".join(sorted(m["label"] for m in ms))
             for doc, ms in sorted(by_document.items(), key=lambda x: (-len(x[1]), x[0]))))
    section("Chunk chưa trích xuất", "Quy định trong các chunk này chưa có trong graph.",
            (f"`{c['chunk_id']}`" for c in chunks.values() if c["is_leaf"] and c["chunk_id"] not in data["extractions"]))
    section("Chunk không có quan hệ nào", "LLM không tìm thấy quan hệ, hoặc mọi quan hệ đều bị loại. Chunk dài thì nên đọc lại.",
            (f"`{cid}` ({chunks[cid]['word_count']} từ)" for cid in sorted(
                (cid for cid in data["extractions"] if not any(f["chunk_id"] == cid for f in facts.values())),
                key=lambda cid: (-chunks[cid]["word_count"], cid))))
    section("Dẫn chiếu không khớp hoàn toàn", "Tìm thấy Điều nhưng không thấy đúng khoản hoặc điểm.",
            (f"`{a}` → `{b}`: {p['text']}" for (a, b), p in data["references"].items() if p["precision"] == "partial"))
    section("Dẫn chiếu mơ hồ, không nối", "Không rõ thuộc văn bản nào nên không đoán.",
            (f"`{a['chunk_id']}`: {a['text']}" for a in data["ambiguous"]))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(out), encoding="utf-8")
