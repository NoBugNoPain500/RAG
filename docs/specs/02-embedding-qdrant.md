# SPEC-INDEX: Tạo vector và lưu vào Qdrant

| Thuộc tính | Giá trị |
|---|---|
| Trạng thái | Đã triển khai trong `src/embedding/` và `src/vectorstore/` |
| Đầu vào | `output/chunks/*.jsonl` ([SPEC-CHUNK](01-chunking.md)) |
| Đầu ra | Một collection Qdrant cho mỗi model embedding |

## Cách chạy

```bash
conda activate rag
cd src
python -m embedding.cli                  # thử cấu hình, API key
python -m vectorstore.index --dry-run    # xem sẽ gửi bao nhiêu, chưa gửi
python -m vectorstore.index              # tạo vector và lưu
python -m vectorstore.search "câu hỏi"   # thử tìm; thêm --mode dense|sparse|hybrid, --full
```

Mọi biến cấu hình nằm trong `.env`, chú thích trong `.env.example`.

## Quy tắc

| ID | Quy tắc |
|---|---|
| I01 | Chunk lá có hai vector: `dense` (theo nghĩa, từ `embed_text`) và `sparse` (theo từ khóa, kiểu BM25). |
| I02 | Chunk cha được lưu không kèm vector: không hiện trong kết quả tìm, lấy bằng `ChunkStore.get(parent_id)`. |
| I03 | Vector từ khóa lấy từng âm tiết và từng cặp âm tiết liền nhau; `250,000` và `250.000` là một. |
| I04 | Tìm hybrid gộp hai danh sách bằng RRF. |
| I05 | Tên collection gồm tên model, nên đổi model không trộn vector. |
| I06 | Chạy lại chỉ tạo vector cho chunk mới hoặc đã đổi. Bị ngắt giữa chừng thì chạy lại sẽ làm tiếp. |
| I07 | Chunk không còn trong file mới bị xóa khỏi Qdrant. Cả tài liệu không còn file thì chỉ cảnh báo, thêm `--prune` mới xóa. |

## Đo thử ngày 2026-12-22

12 câu hỏi tự soạn, model `multilingual-e5-small`, 509 chunk. Mẫu nhỏ, chỉ để phát hiện lỗi lớn.

| Cách tìm | Đúng ở vị trí 1 | Đúng trong 5 kết quả đầu |
|---|---|---|
| dense | 8/12 | 11/12 |
| sparse | 9/12 | 12/12 |
| hybrid | 8/12 | 12/12 |

Mục "Lịch sử sửa đổi" (`VDL_NOIQUY_2026_08__S02`) chỉ xuất hiện ở 1/12 câu, nên hiện chưa lọc.
