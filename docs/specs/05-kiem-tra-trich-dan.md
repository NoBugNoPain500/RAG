# Kiểm tra trích dẫn sau khi trả lời

| Thuộc tính | Giá trị |
|---|---|
| Trạng thái | Đã viết ngày 2026-12-24 trong `src/chat/citations.py`, `src/chat/session.py`. **Chưa chạy, chưa test** |
| Đầu vào | Câu trả lời của LLM và ngữ cảnh đã đưa cho nó ([rerank, merge](04-rerank-merge.md)) |
| Đầu ra | Câu trả lời, kèm cảnh báo khi cần |

## Luồng xử lý

```text
câu trả lời ─► tách "Điều X, văn bản Y" ─► có trong ngữ cảnh?
                                             ├─ có ─► trả lời
                                             └─ không ─► LLM sửa một lần ─► vẫn sai ─► gắn cảnh báo ⚠️
```

## Quy tắc

| ID | Quy tắc |
|---|---|
| C01 | Đối chiếu bằng code. Chỉ gọi thêm LLM một lần, khi có trích dẫn sai. |
| C02 | Trích dẫn đúng khi cặp (văn bản, số điều) có trong tiêu đề điều khoản, trong nguồn của quan hệ, hoặc được điều khoản đã đưa vào dẫn chiếu tới. |
| C03 | Câu trả lời không nói rõ văn bản nào thì chỉ cần số điều có trong ngữ cảnh. |
| C04 | Điều chưa có trong dữ liệu, hoặc do người dùng tự nêu, chỉ được nhắc để nói là chưa có. |
| C05 | Trích dẫn đã đối chiếu đúng ở lượt trước được dùng lại trong cùng phiên. |
| C06 | Dẫn văn bản hết hoặc chưa có hiệu lực mà không nói rõ thì thêm lời nhắc. |
| C07 | Bước sửa bị lỗi thì giữ câu trả lời cũ, kèm cảnh báo. |
| C08 | Báo cáo community không được tính là căn cứ. |

## Không kiểm tra được

- Số khoản, số điểm.
- Con số trong câu trả lời, và việc diễn giải có đúng nội dung điều luật hay không. Phần này cần bộ chấm câu trả lời.
- Danh sách kiểu "Điều 112, 113 và 114": chỉ số đầu tiên được đối chiếu.
- Câu trả lời của nhánh `chat`, vì nhánh này chỉ nói lại hội thoại.
