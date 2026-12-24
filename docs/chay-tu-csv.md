# Chạy trên máy khác hoặc container khi đã có CSV

Dùng khi **LLM đã đọc xong tài liệu và có bộ CSV**, chỉ còn dựng graph, tạo vector và hỏi đáp. Không phải chạy lại bước trích xuất nên không cần GPU lớn.

```
đã có                 còn phải làm
CSV + chunks ─┬─► Neo4j (graph)              bước 4
              ├─► Qdrant (vector tìm kiếm)   bước 5
              └─► Qdrant (vector rerank)     bước 6, không bắt buộc
                       └─► chat              bước 7
```

Chưa có CSV thì xem [chay-tren-may-cuda.md](chay-tren-may-cuda.md) hoặc [chay-tren-container.md](chay-tren-container.md).

## Chọn cách chạy

| Máy của bạn | Neo4j và Qdrant chạy bằng | Làm bước |
|---|---|---|
| Có Docker | Docker | 1, 2, **3A**, 4 → 7 |
| Đang ở trong container, không có Docker hay `sudo` | File tải về, không cần cài | 1, 2, **3B**, 4 → 7 |

Cần có: Linux x86_64, Python 3.11 hoặc 3.12, Internet để tải model, khoảng 15 GB ổ đĩa trống, nên có 8 GB RAM trở lên.

## 1. Chuẩn bị gói dữ liệu trên máy cũ

Gói phải có **cả `csv/` lẫn `chunks/`** của cùng một lần chạy. Chương trình so nội dung từng chunk với CSV, lệch là từ chối.

```
graph_csv_moi/
├── csv/                  chunks, entities, relations, name_pairs, communities (.csv)
├── chunks/               21 file .jsonl
└── build_vectors.npz     không bắt buộc, giúp bước 4 nhanh hơn nhiều
```

Trên máy cũ, ở thư mục gốc dự án:

```bash
python3 -c "import shutil; shutil.make_archive('graph_csv_moi', 'zip', 'csv_data', 'graph_csv_moi')"
scp -P CONG graph_csv_moi.zip TAIKHOAN@DIACHI:~/
```

Gói này có nội dung nội quy công ty. Chỉ gửi qua kênh riêng, không đưa lên nơi công khai.

## 2. Cài đặt trên máy mới

```bash
git clone https://github.com/NoBugNoPain500/RAG.git
cd RAG
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Trong container, hãy clone vào thư mục còn giữ lại khi container bị tạo lại, thường là `/workspace`.

Giải nén gói dữ liệu, thay đường dẫn tới file zip nếu khác:

```bash
mkdir -p csv_data
python -m zipfile -e ~/graph_csv_moi.zip csv_data
ls csv_data/graph_csv_moi             # phải thấy csv và chunks
```

Tạo file cấu hình:

```bash
cp .env.example .env
nano .env
```

Sửa các dòng sau, những dòng khác để nguyên:

| Dòng | Giá trị |
|---|---|
| `NEO4J_PASSWORD=` | Tự đặt, ít nhất 8 ký tự, không có dấu cách, dấu ngoặc kép hay `#` |
| `QDRANT_URL=` | `http://localhost:6333` |
| `RERANK=` | `llm` để dùng ngay; đổi sang `colbert` sau khi làm bước 6 |
| `LLM_MODE=` | `api` hoặc `local` |

Dùng Gemini (`LLM_MODE=api`):

```
LLM_API_KEY=key của bạn
LLM_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai/
LLM_MODEL=gemini-flash-lite-latest
```

Dùng Ollama trên máy (`LLM_MODE=local`): cài và tải model theo mục A5 đến A7 của [chay-tren-container.md](chay-tren-container.md), rồi điền `LLM_LOCAL_MODEL=` tên model đã tải. Nhớ bật Ollama với `OLLAMA_CONTEXT_LENGTH=16384`.

Với `api`, câu hỏi, hội thoại và điều khoản tìm được, gồm cả nội quy công ty, sẽ gửi tới dịch vụ đó. Không muốn vậy thì dùng `local`.

## 3A. Bật Neo4j và Qdrant bằng Docker

```bash
./neo4j.sh start
./qdrant.sh start
```

Đợi khoảng 20 giây rồi sang bước 4.

## 3B. Bật Neo4j và Qdrant trong container, không có Docker

> Các lệnh trong mục này chưa được chạy thử trọn vẹn. Lỗi ở bước nào thì dừng lại ở đó và xem log được in ra.

Tải một lần, ở thư mục gốc dự án. Công cụ nằm trong thư mục `tools` cạnh dự án:

```bash
T="$(cd .. && pwd)/tools"
mkdir -p "$T/jre" "$T/neo4j" "$T/qdrant"
curl -fL "https://api.adoptium.net/v3/binary/latest/21/ga/linux/x64/jre/hotspot/normal/eclipse" | tar -xz -C "$T/jre" --strip-components=1
curl -fL https://dist.neo4j.org/neo4j-community-5.26.25-unix.tar.gz | tar -xz -C "$T/neo4j" --strip-components=1
curl -fL https://github.com/qdrant/qdrant/releases/download/v1.21.0/qdrant-x86_64-unknown-linux-musl.tar.gz | tar -xz -C "$T/qdrant"
```

Đặt mật khẩu Neo4j, lấy từ `.env`. Phải làm **trước lần bật đầu tiên**:

```bash
export JAVA_HOME="$T/jre"
"$T/neo4j/bin/neo4j-admin" dbms set-initial-password "$(sed -n 's/^NEO4J_PASSWORD=//p' .env)"
```

Tạo file khởi động, chép cả khối:

```bash
cat > "$T/start-chat.sh" <<'EOS'
T="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export JAVA_HOME="$T/jre"
if ! curl -s http://localhost:6333/readyz >/dev/null; then
  (cd "$T/qdrant" && QDRANT__SERVICE__HOST=127.0.0.1 QDRANT__TELEMETRY_DISABLED=true \
    nohup ./qdrant > qdrant.log 2>&1 &)
fi
if ! curl -s http://localhost:7474 >/dev/null; then
  rm -f "$T/neo4j/run/neo4j.pid"   # còn sót lại khi container bị tắt đột ngột
  "$T/neo4j/bin/neo4j" start >/dev/null
fi
for i in $(seq 60); do
  curl -s http://localhost:6333/readyz >/dev/null && curl -s http://localhost:7474 >/dev/null && break
  sleep 1
done
curl -s http://localhost:6333/readyz >/dev/null && echo "Qdrant: OK" || echo "Qdrant: LỖI, xem $T/qdrant/qdrant.log"
curl -s http://localhost:7474 >/dev/null && echo "Neo4j: OK" || echo "Neo4j: LỖI, xem $T/neo4j/logs/neo4j.log"
EOS
bash "$T/start-chat.sh"
```

Phải thấy `Qdrant: OK` và `Neo4j: OK`. Container khởi động lại thì chỉ cần chạy lại `bash ../tools/start-chat.sh` ở thư mục gốc dự án, dữ liệu vẫn còn nếu thư mục `tools` còn.

Không tải được Qdrant thì để trống `QDRANT_URL=`: dữ liệu nằm trong thư mục `qdrant_data`. Khi đó mỗi lúc chỉ một chương trình dùng được, và nên giữ `RERANK=llm` vì vector ColBERT sẽ nằm hết trong RAM.

## 4. Dựng graph từ CSV

Từ đây mọi lệnh chạy trong thư mục `src`, khi đã bật `.venv`:

```bash
source .venv/bin/activate
cd src
export D=../csv_data/graph_csv_moi
python -m graph.build_from_csv --csv $D/csv --chunks $D/chunks --allow-partial --check
```

`--check` chỉ kiểm tra, chưa ghi gì. Phải thấy `7984 thực thể, 9165 fact, 8203 cạnh, 641 cụm`.

Bộ CSV hiện tại **cần `--allow-partial`** vì có 1/2757 chunk trích xuất lỗi (`LAW_ATVSLD_2015__D8__K1`). Graph thiếu quan hệ của khoản đó, còn nguyên văn vẫn tìm được qua Qdrant. Nếu báo thiếu nhiều chunk hơn thì `csv` và `chunks` không cùng một bộ, đừng bỏ qua.

Ghi vào Neo4j:

```bash
python -m graph.build_from_csv --csv $D/csv --chunks $D/chunks --allow-partial
```

Kết thúc bằng `Đã ghi Neo4j: 21 Document, 3283 Chunk, 117 MissingRef, 7984 Entity, 9165 Fact, 641 Community`. **Lệnh này thay toàn bộ graph cũ trong Neo4j đó.** Có `build_vectors.npz` thì mất khoảng nửa phút. Không có thì vài phút trên CPU, trong lúc đó không in gì.

## 5. Tạo vector tìm kiếm

```bash
python -m vectorstore.index --chunks $D/chunks
```

Kết thúc bằng `Xong: Qdrant có 3283 chunk.` Có in tiến độ. Bị ngắt thì chạy lại đúng lệnh này, nó làm tiếp.

**Đừng bỏ `--chunks`.** Thiếu nó, chương trình đọc `output/chunks` trong repo, nơi chỉ có 4 tài liệu.

Có GPU NVIDIA thì thêm `EMBEDDING_MODE=cuda` vào trước lệnh ở bước 5 và 6 cho nhanh.

## 6. Vector rerank ColBERT (không bắt buộc)

| `RERANK` | Cần bước 6 | Đặc điểm |
|---|---|---|
| `llm` | Không | Thêm một lượt gọi LLM mỗi câu, dễ gặp lỗi 429 khi hỏi dồn dập |
| `colbert` | Có | Chạy trên máy, không tốn lượt gọi, thêm khoảng 2,3 GB RAM khi chat |
| `off` | Không | Nhanh nhất nhưng hay bỏ sót điều khoản đúng |

```bash
python -m vectorstore.colbert --chunks $D/chunks
```

Tải model khoảng 2,3 GB trong lần đầu. Trên CPU 4 nhân mất khoảng 1–1,5 giờ; bị ngắt thì chạy lại để làm tiếp. Chạy qua SSH thì để chạy nền:

```bash
nohup python -u -m vectorstore.colbert --chunks $D/chunks > ../colbert.log 2>&1 &
tail -f ../colbert.log                # Ctrl+C chỉ thoát phần xem log
```

Khi thấy `Xong: 2757 chunk có vector ColBERT.` thì đổi `RERANK=colbert` trong `.env`.

## 7. Kiểm tra và hỏi đáp

```bash
python -m retrieval "Lương tối thiểu vùng I hiện nay là bao nhiêu?"
```

Lệnh này không gọi LLM để trả lời, chỉ in điều khoản tìm được. Phải có Nghị định 293/2025/NĐ-CP. Nếu có dòng `[cảnh báo]` hay `LỖI` thì xem bảng cuối.

```bash
python -m chat
```

Trong lúc chat: `/local` hoặc `/api` để đổi LLM, `/thoat` để thoát. Thử vài câu:

| Câu hỏi | Kết quả đúng |
|---|---|
| Bố tôi mất thì được nghỉ mấy ngày? | 03 ngày, hưởng nguyên lương, Điều 115 Bộ luật Lao động |
| Công ty có được phạt tiền nhân viên đi trễ không? | Không, Điều 127 Bộ luật Lao động |
| Phép thâm niên theo luật và nội quy khác nhau thế nào? | Luật 01 ngày, nội quy 02 ngày cho mỗi 05 năm |

Sau mỗi câu trả lời, chương trình đối chiếu điều luật được dẫn với các điều khoản tìm được:

| Dòng hiện ra | Ý nghĩa |
|---|---|
| `⚠️ Chưa đối chiếu được trích dẫn` | LLM dẫn điều luật không có trong phần tìm được, đã cho sửa một lần mà vẫn chưa đúng. Phải xem lại văn bản gốc |
| `⚠️ Lưu ý hiệu lực` | Câu trả lời dùng văn bản đã hết hoặc chưa có hiệu lực mà không nói rõ |

Không có cảnh báo cũng chưa chắc con số đã đúng: bước này chỉ kiểm tra số điều và tên văn bản. Chi tiết: [05-kiem-tra-trich-dan.md](specs/05-kiem-tra-trich-dan.md).

Chấm trên 38 câu có sẵn, mất vài phút vì phải giãn nhịp gọi LLM:

```bash
python -m retrieval.evaluate --rerank off
```

Điều luật đúng trong 5 kết quả đầu nên khoảng 29/30.

## Mỗi lần dùng lại

```bash
cd RAG
./neo4j.sh start && ./qdrant.sh start    # container: bash ../tools/start-chat.sh
source .venv/bin/activate
cd src
python -m chat
```

Không phải làm lại bước 4, 5, 6.

## Lỗi thường gặp

| Hiện tượng | Cách xử lý |
|---|---|
| `1/2757 chunk chưa dùng được` | Thêm `--allow-partial` |
| `nội dung chunk đã đổi sau khi xuất CSV` | Dùng `chunks/` nằm cùng gói với `csv/`, đừng chạy lại `chunking.cli` |
| `không kết nối được Neo4j` | Đợi 20 giây rồi thử lại. Docker: `docker logs graphrag-neo4j`. Container: xem `tools/neo4j/logs/neo4j.log` |
| Neo4j báo sai mật khẩu | `.env` đã đổi sau lần bật đầu tiên. Sửa `.env` về mật khẩu cũ |
| `không kết nối được Qdrant` | Chưa bật Qdrant, hoặc cổng 6333 bị chương trình khác dùng |
| `chưa có dữ liệu Qdrant` | Chưa làm bước 5 |
| `ColBERT chưa mã hóa đủ nên tạm không rerank` | Làm nốt bước 6, hoặc đổi sang `RERANK=llm` |
| API trả mã 401 | Sai `LLM_API_KEY` |
| API trả mã 429 hoặc 503 | Hết hạn mức theo phút hoặc dịch vụ quá tải. Đợi một phút, hoặc đổi `LLM_MODEL` |
| Trả lời thiếu về BHXH | Dữ liệu chỉ có bản tóm lược Luật BHXH 2024, không phải lỗi cài đặt |
