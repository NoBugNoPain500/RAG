# Rerank và merge ngữ cảnh

| Thuộc tính | Giá trị |
|---|---|
| Trạng thái | Đã duyệt và triển khai ngày 2026-12-24 trong `src/retrieval/`. **Chưa mã hóa ColBERT xong** (1112/2757 chunk), tạm dùng `RERANK=llm` |
| Đầu vào | Kết quả bước [hiểu câu hỏi](03-hieu-cau-hoi.md): câu gốc, câu viết lại, câu con, `as_of` |
| Đầu ra | Đoạn ngữ cảnh đưa vào prompt trả lời |
| Ngày | 2026-12-24 |

## 1. Đề xuất ngắn gọn

1. **Gộp kết quả tìm của câu gốc và câu viết lại bằng RRF.** Không tốn lượt gọi LLM nào và là phần lợi lớn nhất: điều luật đúng nằm trong 5 kết quả đầu tăng từ 9/12 lên 12/12 câu.
2. **Rerank kiểu ColBERT bằng `BAAI/bge-m3`**, chạy ngay trên máy. Thêm khoảng 0,5 giây, không tốn lượt gọi LLM, không gửi điều khoản ra ngoài. LLM rerank giữ làm lựa chọn thứ hai.
3. **Ghép ngữ cảnh theo ngân sách ký tự**, thứ quan trọng vào trước, thay vì ghép hết rồi cắt đuôi như hiện nay.

## 2. Luồng xử lý

```text
câu gốc ───────► Qdrant top 20 ─┐
câu viết lại ──► Qdrant top 20 ─┴─► [A] gộp RRF ─► 20 ứng viên
                                          │
                     5 ứng viên đầu ─► Neo4j: dẫn chiếu, fact ─► thêm tối đa 10
                                          │
                                [B] bỏ trùng cha/con
                                          │
                                [C] ColBERT rerank, chọn tối đa 8
                                          │
                                [D] luật cứng: hiệu lực, chia chỗ, nguồn
                                          │
                                [E] ghép theo ngân sách ─► prompt trả lời
```

## 3. Hiện tại thiếu gì

- Chỉ tìm bằng câu viết lại, lấy 5 chunk đầu. Điều luật ở hạng 6 trở đi bị mất, trừ khi graph kéo về được.
- Chunk từ graph được nối vào cuối, không so độ liên quan với chunk từ Qdrant.
- Ngữ cảnh dài quá thì cắt đuôi. Đuôi lại là phần quan hệ và phần **"điều khoản chưa có trong dữ liệu"**, tức là mất đúng lời nhắc LLM không được đoán.
- Ngữ cảnh đo được dài 7.500–20.800 ký tự. LLM local chỉ có 22.000 ký tự cho toàn bộ prompt, kể cả hội thoại.

Graph vẫn có ích: trong 3 câu mà Qdrant bỏ lỡ ở top 5, graph kéo lại được điều luật đúng cho 2 câu nhờ dẫn chiếu. Vì vậy chunk từ graph phải được vào vòng rerank.

## 4. Số liệu thử ngày 2026-12-24

12 câu hỏi kiểu đời thường, mỗi câu gắn sẵn điều luật đúng. **Mẫu nhỏ và do Claude tự soạn, chỉ để chọn hướng.** Chênh nhau 1–2 câu chưa nói lên cách nào hơn.

| Cách xếp hạng | Đúng ở hạng 1 | Đúng trong top 5 | MRR | Thêm mỗi câu |
|---|---|---|---|---|
| Chỉ câu gốc | 3/12 | 11/12 | 0,52 | – |
| Chỉ câu viết lại (**hiện tại**) | 6/12 | 9/12 | 0,62 | – |
| Gộp RRF | 4/12 | 12/12 | 0,64 | một lần embedding |
| **RRF + ColBERT `bge-m3`** | **7/12** | **12/12** | **0,76** | **0,4–0,5 giây** |
| RRF + LLM rerank | 9/12 | 12/12 | 0,88 | 2,5 giây, lâu nhất 8,7 |
| RRF + `mmarco-mMiniLMv2-L12` | 6/12 | 12/12 | 0,70 | 3,5 giây |
| RRF + `gte-multilingual-reranker-base` | mới chạy 4 câu | | | 13 giây |
| RRF + `bge-reranker-v2-m3` | mới chạy 2 câu | | | 32 giây |

MRR càng gần 1 thì điều luật đúng càng đứng gần đầu.

Cách đo:

- Máy: i5-8265U, 4 nhân, không có GPU. Mỗi câu rerank 20 ứng viên từ Qdrant. **Chưa đo khi thêm ứng viên từ graph.**
- ColBERT cộng điểm của câu gốc và câu viết lại. Chỉ dùng câu viết lại thì đúng ở hạng 1 còn 5/12, MRR 0,66.
- Thời gian ColBERT chưa gồm việc đọc vector chunk từ Qdrant, vì bản thử giữ vector trong bộ nhớ.
- Model local đo với `OMP_NUM_THREADS=4`. **Không đặt biến này thì ColBERT mất 3,7 giây**, vì bản PyTorch đang cài bị xung đột luồng với OpenBLAS.
- LLM rerank gặp lỗi 429 một lần, tự thử lại thì qua.

### Sau khi triển khai

30 câu tra cứu trong `eval/cau-hoi.json`, gồm cả ứng viên từ graph:

| Cách | Đúng ở hạng 1 | Trong top 5 | Đủ mọi ý | MRR |
|---|---|---|---|---|
| Cũ: chỉ câu viết lại, 5 chunk | 16/30 | 23/30 | 21/30 | 0,62 |
| Mới, `RERANK=off` | 17/30 | 29/30 | 28/30 | 0,74 |
| **Mới, `RERANK=llm`** | **25/30** | **29/30** | **29/30** | **0,89** |

Một lượt rerank trong lần chấm này bị lỗi 503 và dùng thứ tự RRF. `RERANK=colbert` chưa chấm được đủ bộ; trên 11 câu có đáp án đã mã hóa, top 5 tăng từ 8 lên 11.

Khác với thiết kế ban đầu:

- Vector ColBERT nằm ở collection riêng, không chung với vector tìm kiếm.
- Chunk cha được thay bằng các chunk lá của nó, nên không cần tính điểm cho chunk cha.
- Mỗi lần chọn có tối đa 3 chunk của văn bản không còn hoặc chưa có hiệu lực, và luôn tìm thêm trong văn bản thay thế.
- Thiếu vector ColBERT quá 10% ứng viên thì giữ thứ tự RRF.

## 5. Chọn cách rerank

Cross-encoder phải đọc lại cả câu hỏi lẫn 20 điều khoản ở mỗi lần hỏi. ColBERT mã hóa sẵn điều khoản từ lúc index, khi hỏi chỉ mã hóa câu hỏi rồi so từng từ, nên nhanh hơn nhiều trên CPU.

| Cách | Ưu điểm | Nhược điểm | Kết luận |
|---|---|---|---|
| **ColBERT `bge-m3`** | Nhanh nhất, chạy tại chỗ, không tốn hạn mức, giấy phép MIT | Phải mã hóa sẵn; tốn RAM và chỗ lưu | **Chọn làm mặc định** |
| LLM | Điểm cao nhất trong bản thử | Thêm một lượt gọi, dễ gặp 429; gửi điều khoản ra ngoài khi dùng `api` | Lựa chọn thứ hai |
| Cross-encoder | Không cần mã hóa sẵn | Chậm trên CPU | Để dành khi có GPU |
| `jina-colbert-v2` | Hỗ trợ tiếng Việt | Giấy phép cấm dùng thương mại, phải chạy code tải về | Loại, không đo |

Khi dùng LLM rerank, LLM chỉ nhận và trả về **số thứ tự** ứng viên. Code bỏ số lạ, số trùng, nên LLM không thể bịa thêm điều khoản.

### Cách tích hợp ColBERT

- Thêm vector `colbert` (nhiều vector cho mỗi chunk, so bằng MaxSim) vào Qdrant. Chỉ dùng để rerank nên tắt HNSW cho vector này.
- Chunk từ graph cũng có sẵn vector vì cùng `chunk_id`. Chunk cha không có vector thì lấy điểm cao nhất của các chunk con.
- Code tự đặt số luồng, không bắt người dùng nhớ `OMP_NUM_THREADS`.
- Giữ `multilingual-e5-small` để tìm vòng đầu. Dùng `bge-m3` cho cả hai việc là hướng thử sau.

## 6. Quy tắc sau rerank (code quyết định)

| ID | Quy tắc |
|---|---|
| M01 | Luôn giữ 2 ứng viên đầu của RRF, kể cả khi bước rerank không chọn. |
| M02 | Chunk cha và chunk con không cùng xuất hiện; giữ chunk con khớp hơn. |
| M03 | Văn bản hết hoặc chưa có hiệu lực tại `as_of` thì xếp sau văn bản còn hiệu lực, có ghi nhãn, không loại bỏ. |
| M04 | Có câu con thì mỗi câu được ít nhất 2 chunk, để câu so sánh không bị một phía chiếm hết. |
| M05 | Chỉ đưa vào fact có chunk nguồn đã được chọn, trừ fact cho thấy hai nguồn ghi khác nhau. |

## 7. Ghép ngữ cảnh

Thêm lần lượt cho tới khi hết ngân sách. Chunk nào không vừa thì bỏ cả chunk, không cắt giữa câu.

| Thứ tự | Phần | Phần ngân sách |
|---|---|---|
| 1 | Quy tắc trả lời và điều khoản đang thiếu | Luôn có |
| 2 | Chunk đã chọn, theo thứ hạng, kèm trích dẫn và nhãn hiệu lực | Khoảng 70% |
| 3 | Fact, ưu tiên fact có hai nguồn ghi khác nhau | Khoảng 20% |
| 4 | Báo cáo community, chỉ với câu `global` | Khoảng 10%; riêng `global` là 50% |

Ngân sách đề xuất: 12.000 ký tự với LLM local, 20.000 với API. Các tỉ lệ này là điểm xuất phát, sẽ chỉnh theo kết quả đo.

## 8. Khi có lỗi

| Tình huống | Xử lý |
|---|---|
| Không nạp được `bge-m3`, chunk chưa có vector `colbert` | Dùng thứ tự RRF, vẫn trả lời, và cảnh báo |
| Đang dùng LLM rerank mà bị 429, hết giờ, JSON hỏng | Dùng thứ tự RRF; không thử lại quá một lần |
| Neo4j lỗi | Báo lỗi như hiện nay, không âm thầm bỏ qua |

## 9. Cái giá phải trả

| Khoản | Mức ước tính |
|---|---|
| Mã hóa sẵn 2757 chunk lá | Khoảng 1–1,5 giờ trên CPU máy này, làm một lần; sau đó chỉ làm chunk mới hoặc đã đổi |
| Chỗ lưu vector | 2,6 GB ở float32, 1,3 GB ở float16, 0,7 GB ở int8 |
| RAM khi chat | Thêm khoảng 2,3 GB cho model |
| Thời gian mỗi câu | Thêm khoảng 0,5 giây |
| Lượt gọi LLM | Không thêm: vẫn 2 lượt gồm hiểu câu hỏi và trả lời |

Đề xuất lưu float16. Chưa đo xem nén xuống float16 hay int8 có làm giảm chất lượng không.

## 10. Thứ tự làm nếu được duyệt

1. Gộp RRF câu gốc và câu viết lại.
2. Ghép ngữ cảnh theo ngân sách, quy tắc M02 và M05.
3. Mã hóa sẵn vector ColBERT vào Qdrant, rerank, quy tắc M01. Công tắc `RERANK=colbert|llm|off`.
4. Hiệu lực và câu con: M03, M04. Phần này cần bước hiểu câu hỏi xong trước.
5. Đo lại trên bộ khoảng 30 câu, gồm cả ứng viên từ graph, so `colbert`, `llm` và `off`.

**Giữ rerank bật mặc định khi**, trên bộ 30 câu: tỉ lệ đúng ở hạng 1 cao hơn rõ so với chỉ RRF, và top 5 không kém đi. Không đạt thì để `off`.

## 11. Cần bạn quyết định

| # | Câu hỏi | Đề xuất |
|---|---|---|
| 1 | Chọn ColBERT làm mặc định, chấp nhận mã hóa sẵn 1–1,5 giờ và thêm khoảng 2,3 GB RAM? | Có, kèm công tắc đổi sang `llm` hoặc `off` |
| 2 | Nội quy và luật ghi khác nhau thì theo bên nào? | Nêu cả hai. Nội quy không được trái luật, nên nội quy kém có lợi hơn cho người lao động thì cảnh báo và theo luật |

Câu 2 là **thay đổi so với hiện tại**: `source_priority` trong `ontology.yaml` đang luôn ưu tiên nội quy VDL trước mọi nguồn khác.
