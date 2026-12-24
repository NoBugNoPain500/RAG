# Hướng dẫn chạy trên container qua SSH

Đi từ lúc vừa clone dự án đến khi có graph trong Neo4j, và cách chạy lại khi container khởi động lại hoặc khi muốn làm lại từ đầu.

**Mọi lệnh gõ trên server, sau khi đã SSH vào**, trừ lệnh `scp` ở bước B7. Máy cá nhân không phải cài gì. Không cần Docker, `sudo` hay mở cổng ra ngoài.

| Bạn đang ở tình huống nào | Xem phần |
|---|---|
| Lần đầu, vừa clone xong | A, rồi B |
| Container bị tắt hoặc tạo lại, muốn làm tiếp | C |
| Muốn xóa kết quả và chạy lại từ đầu | D |
| Gặp lỗi | E |

## Hệ thống gồm những gì

```
data/*.md ─► chunk ─► vector (Qdrant) ─► LLM đọc chunk ─► CSV ─► graph (Neo4j) ─► hỏi thử
             B1       B2                 B3, B4           B5     B6               B6
```

| Thành phần | Nằm ở đâu | Phải bật trước khi dùng |
|---|---|---|
| Mã nguồn, tài liệu luật, `.env` | `/workspace/Project/RAG` | |
| Thư viện Python | `/workspace/Project/RAG/.venv` | có, `start.sh` làm giúp |
| Vector (Qdrant) | `/workspace/Project/RAG/qdrant_data` | không, chỉ là một thư mục |
| CSV, báo cáo, cache | `/workspace/Project/RAG/output/graph_csv` | |
| Neo4j và dữ liệu graph | `/workspace/tools/neo4j` | có, `start.sh` làm giúp |
| Ollama (chạy LLM) | `/workspace/tools/ollama` | có, `start.sh` làm giúp |
| Model LLM, 24 GB | `/workspace/.ollama` | |

Tất cả nằm trong `/workspace` vì chỉ thư mục này còn lại khi container bị tạo lại. Gõ `echo ~` để kiểm tra: nếu kết quả không phải `/workspace` thì thay đường dẫn trong các lệnh bên dưới. Dự án clone ở chỗ khác thì cũng thay `/workspace/Project/RAG`.

Đã có bộ CSV rồi thì xem [chay-tu-csv.md](chay-tu-csv.md), không cần Ollama hay GPU lớn.

---

## A. Cài đặt lần đầu

Làm lần lượt, bước nào lỗi thì dừng lại ở đó và xem phần E.

### A1. Kiểm tra máy

```bash
nvidia-smi
df -h /workspace
python3 --version
```

- `nvidia-smi` phải hiện tên GPU. Model mặc định cần khoảng 32 GB VRAM (ví dụ RTX 5090). Ít hơn thì xem bảng chọn model trong `chay-tren-may-cuda.md`.
- Cột `Avail` nên từ 50 GB trở lên.
- Nên dùng Python 3.12. Bản 3.15 chưa cài được `sentence-transformers`.

### A2. Cài thư viện Python

```bash
cd /workspace/Project/RAG
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt zstandard
```

`.venv` là môi trường Python riêng của dự án. Khi đã bật, đầu dòng lệnh có chữ `(.venv)`. Bước này tải vài GB vì có PyTorch.

Kiểm tra PyTorch có thấy GPU không:

```bash
python -c "import torch; print(torch.cuda.is_available())"
```

Phải in `True`.

### A3. Tạo file `.env`

```bash
cd /workspace/Project/RAG
cp .env.example .env
nano .env
```

Tìm dòng `NEO4J_PASSWORD=` ở gần cuối và tự đặt mật khẩu, ít nhất 8 ký tự, không có dấu cách, dấu ngoặc kép hay `#`. Lưu bằng `Ctrl+O`, `Enter`, rồi thoát bằng `Ctrl+X`.

**Chỉ sửa một dòng đó.** Đặc biệt:

- `QDRANT_URL=` để trống. Điền vào là chương trình đi tìm một server Qdrant không tồn tại.
- `EMBEDDING_MODE=cpu` giữ nguyên, để dành GPU cho LLM.
- Các dòng `LLM_...` bỏ qua, không cần API key.

Kiểm tra:

```bash
grep -E '^(QDRANT_URL|QDRANT_PATH|EMBEDDING_MODE)=' .env
```

Phải thấy:

```
EMBEDDING_MODE=cpu
QDRANT_URL=
QDRANT_PATH=qdrant_data
```

### A4. Cài Neo4j

Neo4j cần Java, nên tải cả hai:

```bash
mkdir -p /workspace/tools/jre /workspace/tools/neo4j /workspace/tools/ollama
curl -fL "https://api.adoptium.net/v3/binary/latest/21/ga/linux/x64/jre/hotspot/normal/eclipse" | tar -xz -C /workspace/tools/jre --strip-components=1
curl -fL https://dist.neo4j.org/neo4j-community-5.26.25-unix.tar.gz | tar -xz -C /workspace/tools/neo4j --strip-components=1
```

Kiểm tra, phải in `openjdk version "21...`:

```bash
export JAVA_HOME=/workspace/tools/jre
$JAVA_HOME/bin/java -version
```

Đặt mật khẩu cho Neo4j, lấy từ `.env`:

```bash
cd /workspace/Project/RAG
/workspace/tools/neo4j/bin/neo4j-admin dbms set-initial-password "$(sed -n 's/^NEO4J_PASSWORD=//p' .env)"
```

Phải thấy `Changed password for user 'neo4j'`. Lệnh này chỉ có tác dụng **trước lần bật Neo4j đầu tiên**. Sau đó sửa `.env` không làm đổi mật khẩu của Neo4j; muốn đổi thì xem D4.

### A5. Cài Ollama

```bash
curl -fL https://ollama.com/download/ollama-linux-amd64.tar.zst -o /workspace/tools/ollama.tar.zst
python -c "import sys,zstandard; zstandard.ZstdDecompressor().copy_stream(sys.stdin.buffer, sys.stdout.buffer)" < /workspace/tools/ollama.tar.zst | tar -x -C /workspace/tools/ollama
ls -l /workspace/tools/ollama/bin/ollama
```

Dòng cuối phải hiện file `ollama`. Khi đó xóa file tải về để lấy lại 1,8 GB:

```bash
rm /workspace/tools/ollama.tar.zst
```

Đừng dùng `curl ... install.sh | sh`: cách đó cần quyền root và cài ra ngoài `/workspace`, nên sẽ mất khi container bị tạo lại.

### A6. Tạo file khởi động `start.sh`

File này bật `.venv`, Ollama và Neo4j rồi đưa bạn vào thư mục `src`. Chép cả khối:

```bash
cat > /workspace/tools/start.sh <<'EOF'
RAG_DIR=/workspace/Project/RAG
source "$RAG_DIR/.venv/bin/activate"
export JAVA_HOME=/workspace/tools/jre
export PATH=/workspace/tools/ollama/bin:$PATH
export MODEL=qwen3.6:35b-a3b-q4_K_M

if ! curl -s http://localhost:11434/api/version >/dev/null; then
  OLLAMA_CONTEXT_LENGTH=16384 OLLAMA_NUM_PARALLEL=2 OLLAMA_FLASH_ATTENTION=1 OLLAMA_KEEP_ALIVE=-1 \
    nohup ollama serve > /workspace/tools/ollama.log 2>&1 &
fi
if ! curl -s http://localhost:7474 >/dev/null; then
  rm -f /workspace/tools/neo4j/run/neo4j.pid   # còn sót lại khi container bị tắt đột ngột
  /workspace/tools/neo4j/bin/neo4j start >/dev/null
fi

for i in $(seq 60); do
  curl -s http://localhost:11434/api/version >/dev/null && curl -s http://localhost:7474 >/dev/null && break
  sleep 1
done
curl -s http://localhost:11434/api/version >/dev/null && echo "Ollama: OK" || echo "Ollama: LỖI, xem /workspace/tools/ollama.log"
curl -s http://localhost:7474 >/dev/null && echo "Neo4j: OK" || echo "Neo4j: LỖI, xem /workspace/tools/neo4j/logs/neo4j.log"
cd "$RAG_DIR/src"
EOF
```

Chạy nó:

```bash
source /workspace/tools/start.sh
```

Đợi tối đa một phút, phải thấy:

```
Ollama: OK
Neo4j: OK
```

Phải gõ `source`, không gõ `bash`: dùng `bash` thì `.venv`, `PATH` và `MODEL` không có tác dụng trong cửa sổ của bạn.

### A7. Tải model

```bash
ollama pull $MODEL
ollama list
```

`ollama list` phải có `qwen3.6:35b-a3b-q4_K_M`. Bị ngắt giữa chừng thì chạy lại lệnh `pull`, nó tải tiếp.

Đến đây là cài xong, không phải làm lại phần A nữa.

---

## B. Chạy pipeline

Mỗi khi SSH vào hoặc mở thêm terminal, chạy lệnh này trước. Mọi lệnh ở phần B đều cần nó:

```bash
source /workspace/tools/start.sh
```

### B1. Tách tài liệu thành chunk

```bash
python -m chunking.cli
```

Đọc `data/*.md`, ghi vào `output/chunks`. Cả 21 tài liệu phải báo `ĐẠT`, tổng cộng 3283 chunk, trong đó 2757 chunk lá (loại sẽ đưa cho LLM đọc).

### B2. Tạo vector

```bash
EMBEDDING_MODE=cuda python -m vectorstore.index
```

Ghi vào `qdrant_data`. Phải kết thúc bằng `Xong: Qdrant có 3283 chunk.` Lần đầu có tải thêm model embedding nhỏ. Dòng cảnh báo về `HF_TOKEN` bỏ qua được.

### B3. Chạy thử 10 chunk

```bash
time python -m graph.export_csv --urls http://localhost:11434/v1 --model $MODEL --parallel 2 --limit 10
ollama ps
```

- Lần đầu im lặng một lúc sau `Loading weights`, vì model đang được nạp vào GPU.
- Xong thì có dòng `Đã ghi ... cặp tên, ... cụm vào .... Còn 2747 chunk chưa làm`.
- `ollama ps` phải ghi `100% GPU`.
- Dòng `real` là thời gian chạy. Nhân với 276 để ước lượng phần đọc chunk ở B4; sau đó còn gộp tên và viết báo cáo cụm.

Xem quan hệ LLM rút ra:

```bash
python - <<'EOF'
import csv
for r in csv.DictReader(open("../output/graph_csv/csv/relations.csv", encoding="utf-8-sig")):
    print(r["source_name"], "|", r["type"], "|", r["target_name"], "|", r["value"], "|", r["condition"], "|", r["issue"])
EOF
```

So với luật trước khi chạy hết:

- Điều 21 khoản 1: khám sức khỏe hằng năm; nhóm nặng nhọc, độc hại... ít nhất 06 tháng một lần.
- Điều 38 khoản 4: ít nhất 1,5 tháng lương, cộng thêm 0,4 tháng cho mỗi 1%; từ 81% ít nhất 30 tháng.

Cột cuối (`issue`) có chữ nghĩa là dòng đó sẽ bị loại. Cột đó trống không có nghĩa là dòng đó đúng.

### B4. Chạy toàn bộ 2757 chunk

```bash
nohup python -u -m graph.export_csv --urls http://localhost:11434/v1 --model $MODEL --parallel 2 > /workspace/export.log 2>&1 &
```

`nohup ... &` cho chương trình chạy nền. Xem tiến độ:

```bash
tail -f /workspace/export.log
```

`Ctrl+C` chỉ thoát phần xem log, việc chạy vẫn tiếp tục. Kiểm tra còn chạy không:

```bash
pgrep -af graph.export_csv
```

Không in ra gì nghĩa là đã xong hoặc đã dừng. Xem kết quả:

```bash
tail -5 /workspace/export.log
python -c "import csv,collections; print(collections.Counter(r['status'] for r in csv.DictReader(open('../output/graph_csv/csv/chunks.csv', encoding='utf-8-sig'))))"
```

Đạt khi có `Counter({'ok': 2757})` và log không có `Có N lỗi`. Chưa đạt thì **chạy lại đúng lệnh `nohup` ở trên**, chunk đã xong không làm lại.

Đọc xong các chunk thì tới bước gộp tên, log có dạng `Hợp nhất tên: ... cần hỏi LLM ...`, rồi cứ 10 lô in một dòng kèm thời gian còn lại. Bước này cũng lưu sau từng lô nên chạy lại sẽ làm tiếp. Đừng để hai lệnh `export_csv` chạy cùng lúc: chúng ghi đè cache của nhau.

**Muốn nhanh hơn:** tăng số request song song từ 2 lên 4. Hai số phải bằng nhau: `OLLAMA_NUM_PARALLEL` trong `start.sh` và `--parallel`.

```bash
pkill -u $USER -f graph.export_csv
sed -i 's/OLLAMA_NUM_PARALLEL=[0-9]*/OLLAMA_NUM_PARALLEL=4/' /workspace/tools/start.sh
pkill -u $USER -x ollama; sleep 5
source /workspace/tools/start.sh
nohup python -u -m graph.export_csv --urls http://localhost:11434/v1 --model $MODEL --parallel 4 > /workspace/export.log 2>&1 &
```

Khi model đã nạp xong, `ollama ps` phải vẫn ghi `100% GPU`. Có phần CPU thì hạ cả hai số về 2. Nếu `grep -i parallel /workspace/tools/ollama.log` báo model không hỗ trợ chạy song song thì tăng số này không có tác dụng.

### B5. Kiểm tra CSV

```bash
python -m graph.build_from_csv --check
less ../output/graph_csv/report.md
```

Chưa ghi gì vào Neo4j. Trong báo cáo, xem các tên đã gộp, các giá trị mâu thuẫn và các mục bị loại. Thoát `less` bằng phím `q`.

Các file trong `output/graph_csv/csv`:

| File | Nội dung |
|---|---|
| `chunks.csv` | trạng thái từng chunk |
| `entities.csv` | thực thể |
| `relations.csv` | quan hệ |
| `name_pairs.csv` | các cặp tên và quyết định gộp hay không |
| `communities.csv` | các cụm và tóm tắt |

Có thể sửa CSV rồi làm tiếp B6, không cần chạy lại LLM. Nhưng chạy lại `export_csv` sẽ ghi đè các file này.

### B6. Dựng graph và hỏi thử

```bash
python -m graph.build_from_csv
```

Thay toàn bộ graph cũ trong Neo4j. Phải kết thúc bằng `Đã ghi Neo4j: 21 Document, 3283 Chunk, ...`.

```bash
python -m graph.search "Người lao động bị tai nạn lao động được bồi thường bao nhiêu?"
python -m graph.search "Có những nhóm quy định nào về an toàn lao động?" --global
```

Lệnh in ra các điều khoản và quan hệ tìm được. Để LLM viết câu trả lời, dùng chat:

```bash
python -m chat                # theo LLM_MODE trong .env
python -m chat --llm local    # hoặc --llm api, thêm --model TÊN nếu cần
```

Trong lúc chat, gõ `/local [model]` hoặc `/api [model]` để đổi LLM mà không mất hội thoại. Chuyển sang `/api` thì hội thoại trước đó cũng được gửi ra dịch vụ ngoài.

### B7. Tải kết quả về máy mình

Trên server:

```bash
python -c "import shutil; shutil.make_archive('/workspace/graph_csv', 'zip', '../output/graph_csv')"
ls -lh /workspace/graph_csv.zip
```

Trên **máy của bạn**, thay cổng, tài khoản và địa chỉ bằng thông tin vẫn dùng để SSH:

```bash
scp -P CONG TAIKHOAN@DIACHI:/workspace/graph_csv.zip .
```

---

## C. Container khởi động lại, muốn làm tiếp

Dấu hiệu: tên máy sau `@` thay đổi, hoặc báo `ollama: command not found`. File trong `/workspace` vẫn còn, chỉ các chương trình đang chạy bị tắt.

**1. Bật lại mọi thứ:**

```bash
source /workspace/tools/start.sh
```

Phải thấy `Ollama: OK` và `Neo4j: OK`. Không cần cài lại, tải lại model hay đặt lại mật khẩu.

**2. Xem đã làm đến đâu:**

```bash
ls ../output/chunks ../qdrant_data
ls ../output/graph_csv/cache/extractions | wc -l
ls ../output/graph_csv/csv
```

Số ở lệnh thứ hai là số chunk LLM đã đọc xong, đủ là 2757.

**3. Làm tiếp:**

| Tình trạng | Làm gì |
|---|---|
| Chưa có `qdrant_data` | Làm từ B1 |
| Chưa đủ 2757, hoặc chưa có `communities.csv` | Chạy lại lệnh `nohup` ở B4, nó làm tiếp phần còn thiếu |
| Đủ 2757 và có `communities.csv` | Làm B5, B6 |
| Đã dựng graph xong từ trước | Không phải làm gì, graph vẫn còn. Gõ thử lệnh `graph.search` ở B6 |

**Có mã nguồn mới trên GitHub:**

```bash
cd /workspace/Project/RAG
git pull
pip install -r requirements.txt
cd src
```

---

## D. Chạy lại từ đầu

Chọn mức nhỏ nhất đủ dùng:

| Muốn gì | Mức |
|---|---|
| Lần chạy trước bị ngắt, muốn làm nốt | Không xóa gì, xem C |
| Cho LLM đọc lại toàn bộ chunk | D1 |
| Làm lại cả chunk và vector, ví dụ sau khi sửa `data/` | D2 |
| Làm lại mọi thứ, kể cả graph trong Neo4j | D3 |
| Quên hoặc muốn đổi mật khẩu Neo4j | D4 |
| Cài lại toàn bộ công cụ | D5 |

Đổi model, prompt hoặc `ontology.yaml` thì không cần xóa: chương trình tự biết chunk nào phải làm lại. Giữ nguyên tất cả mà chạy lại từ đầu thì kết quả thường gần như cũ.

**Trước mọi mức, dừng lần chạy cũ:**

```bash
source /workspace/tools/start.sh
pkill -u $USER -f graph.export_csv
```

### D1. Cho LLM đọc lại từ đầu

Cất kết quả cũ sang tên khác có ghi ngày giờ:

```bash
mv ../output/graph_csv ../output/graph_csv_$(date +%m%d_%H%M)
```

Rồi làm từ **B3** đến **B6**. Khi chắc chắn không cần bản cũ nữa, xem tên bằng `ls ../output` rồi xóa bằng `rm -r`.

### D2. Làm lại cả chunk và vector

```bash
mv ../output/graph_csv ../output/graph_csv_$(date +%m%d_%H%M)
rm -r ../qdrant_data
```

Rồi làm từ **B1** đến **B6**. Vector tạo lại nhanh nên không cần cất. `output/chunks` không phải xóa, B1 sẽ ghi đè.

### D3. Làm lại mọi thứ, kể cả graph

Thường không cần, vì B6 đã tự thay graph cũ. Chỉ dùng khi muốn Neo4j trống hoàn toàn. Lệnh này **xóa hẳn mọi dữ liệu trong Neo4j**:

```bash
mv ../output/graph_csv ../output/graph_csv_$(date +%m%d_%H%M)
rm -r ../qdrant_data
/workspace/tools/neo4j/bin/neo4j stop
rm -r /workspace/tools/neo4j/data
mkdir /workspace/tools/neo4j/data
/workspace/tools/neo4j/bin/neo4j-admin dbms set-initial-password "$(sed -n 's/^NEO4J_PASSWORD=//p' ../.env)"
source /workspace/tools/start.sh
```

Phải thấy `Neo4j: OK`. Rồi làm từ **B1** đến **B6**.

### D4. Đổi mật khẩu Neo4j

Sửa `NEO4J_PASSWORD` trong `.env`, rồi xóa dữ liệu Neo4j và đặt lại:

```bash
nano ../.env
/workspace/tools/neo4j/bin/neo4j stop
rm -r /workspace/tools/neo4j/data
mkdir /workspace/tools/neo4j/data
/workspace/tools/neo4j/bin/neo4j-admin dbms set-initial-password "$(sed -n 's/^NEO4J_PASSWORD=//p' ../.env)"
source /workspace/tools/start.sh
python -m graph.build_from_csv
```

Lệnh cuối dựng lại graph từ CSV đã có, không cần LLM.

### D5. Cài lại toàn bộ công cụ

Chỉ dùng khi công cụ bị hỏng. Tắt hết rồi xóa:

```bash
/workspace/tools/neo4j/bin/neo4j stop
pkill -u $USER -x ollama
deactivate
cd /workspace/Project/RAG
rm -r /workspace/tools .venv
```

Rồi làm lại phần A, **bỏ qua A3** vì `.env` vẫn còn. Lệnh trên xóa cả graph trong Neo4j; CSV, vector và model LLM vẫn còn, nên sau phần A chỉ cần làm B5, B6.

### Tắt hệ thống khi không dùng

Trả lại GPU cho người khác, dữ liệu vẫn còn:

```bash
pkill -u $USER -f graph.export_csv
pkill -u $USER -x ollama
/workspace/tools/neo4j/bin/neo4j stop
```

---

## E. Lỗi thường gặp

| Hiện tượng | Nguyên nhân và cách xử lý |
|---|---|
| `ollama: command not found` | Chưa chạy `source /workspace/tools/start.sh`, hoặc đã chạy bằng `bash` |
| `No module named 'graph'` | Như trên: chưa ở thư mục `src` hoặc chưa bật `.venv` |
| `JAVA_HOME is not defined correctly` | Như trên. Vẫn lỗi thì `ls /workspace/tools/jre/bin/java`, không có thì làm lại A4 |
| `không kết nối được Qdrant tại http://localhost:6333` | Để trống `QDRANT_URL=` trong `.env`, rồi gõ `unset QDRANT_URL` |
| Qdrant báo thư mục đang được dùng | Một chương trình khác đang mở `qdrant_data`, đợi nó xong |
| `không dùng được CUDA` | Làm lại lệnh kiểm tra ở A2. Tạm thời có thể bỏ `EMBEDDING_MODE=cuda` ở B2 để dùng CPU |
| `Ollama: LỖI` | `tail -30 /workspace/tools/ollama.log` |
| `Neo4j: LỖI` | `tail -30 /workspace/tools/neo4j/logs/neo4j.log` |
| Neo4j báo sai mật khẩu | `.env` khác mật khẩu đã đặt ở A4. Sửa `.env` cho khớp, hoặc làm D4 |
| Đứng lâu sau `Loading weights` | Đang nạp model vào GPU. Quá 5 phút mà `nvidia-smi` vẫn trống thì xem `ollama.log` |
| `ollama ps` có phần CPU, hoặc GPU hết bộ nhớ | Trong `start.sh` sửa thành `OLLAMA_NUM_PARALLEL=1`, gõ `pkill -u $USER -x ollama`, đợi vài giây rồi `source` lại, và chạy với `--parallel 1` |
| `Có N lỗi` sau khi trích xuất | Chạy lại đúng lệnh đó |
| Vài chunk chạy lại nhiều lần vẫn lỗi | Dựng graph thiếu các chunk đó: `python -m graph.build_from_csv --allow-partial` |
| `No space left on device` | `du -sh /workspace/* /workspace/.ollama` để xem thứ gì chiếm chỗ |
| Không có `nano` | Dùng `vi`, hoặc `sed -i 's/^NEO4J_PASSWORD=.*/NEO4J_PASSWORD=matkhau/' .env` |
