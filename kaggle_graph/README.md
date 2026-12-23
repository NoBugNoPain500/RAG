# Chạy cả pipeline trên Kaggle

Folder này chỉ có phần riêng của Kaggle. Mọi xử lý nằm trong `src/`, nên xóa folder này thì project vẫn chạy bình thường.

| File | Việc |
|---|---|
| `pack.py` | gom `src/` và `data/` thành `output/upload.zip` (không có `.env`) |
| `kaggle_build_graph.ipynb` | chunking → Qdrant → LLM → CSV → Neo4j → hỏi thử |
| `test_kaggle.py` | test cho hai file trên |

## Cách chạy

1. `python kaggle_graph/pack.py`, tải `kaggle_graph/output/upload.zip` lên một Kaggle dataset **Private** (trong đó có nội quy công ty). Sửa code hoặc tài liệu thì làm lại bước này.
2. Import notebook, chọn GPU T4 x2, bật Internet, Add Input dataset trên, chạy từng ô.
3. Neo4j trên Kaggle mất khi hết phiên. Để có cùng graph trên máy bạn, tải `graph_csv.zip`, giải nén vào `output/graph_csv/`, rồi:

```bash
./neo4j.sh start
cd src
python -m graph.build_from_csv --check   # viết output/graph_csv/report.md, chưa ghi gì
python -m graph.build_from_csv           # THAY toàn bộ graph đang có trong Neo4j
```

## Khi gặp vấn đề

- `ollama ps` không ghi 100% GPU, hoặc báo thiếu bộ nhớ: đặt `PARALLEL = 1`.
- Đổi model: sửa `MODEL` và `SPLIT` ở ô đầu, Restart session rồi chạy lại. Mọi chunk sẽ được trích xuất lại.
- Hết giờ giữa chừng: tải `graph_cache.zip`, đưa lên dataset, Add Input ở phiên sau rồi chạy lại từ đầu; chunk đã xong không làm lại.
- `build_from_csv` báo "nội dung chunk đã đổi": tài liệu hoặc code chunking trên máy bạn khác bản đã tải lên Kaggle.
