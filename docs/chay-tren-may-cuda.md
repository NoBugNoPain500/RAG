# Chạy trên máy có CUDA, từ tài liệu đến graph

```
data/*.md ─► chunking ─► Qdrant ─► LLM đọc chunk ─► CSV ─► Neo4j ─► hỏi thử
             bước 3      bước 4    bước 5, 6              bước 7   bước 8
```

Dự án hiện dừng ở bước tìm ngữ cảnh cho câu hỏi. Phần LLM viết câu trả lời chưa có.

Các lệnh dưới đây dành cho Linux. Chạy lại lệnh nào cũng được: phần đã xong không làm lại.

## Cần có

- GPU NVIDIA, gõ `nvidia-smi` phải thấy GPU
- Python 3.12 (đã thử với bản này; 3.15 chưa cài được `sentence-transformers`)
- Docker hoặc Podman, để chạy Neo4j. Không có thì xem mục "Chạy trong container"
- Khoảng 50 GB ổ đĩa trống và có Internet để tải model

Chọn model theo **tổng** VRAM. Cột cuối là ước lượng, cách kiểm tra nằm ở bước 5.

| VRAM | Model | Ghi chú |
|---|---|---|
| từ 32 GB (một GPU như RTX 5090, hoặc 2 × 16 GB) | `qwen3.6:35b-a3b-q4_K_M` (24 GB) | Nên dùng. Đã thử 10 chunk trên 2 × T4, số liệu đúng |
| 24 GB | `qwen3.6:27b-q4_K_M` (17 GB) | Chưa thử, chậm hơn. Đọc kỹ kết quả bước 5 |
| dưới 24 GB | không nên chạy LLM ở đây | `qwen3:14b` vừa bộ nhớ nhưng đã thử và hiểu sai số liệu. Hãy trích xuất trên Kaggle (`kaggle_graph/README.md`), rồi làm theo mục "Đã có CSV từ Kaggle" |

## 1. Cài đặt

```bash
git clone https://github.com/NoBugNoPain500/RAG.git
cd RAG
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -c "import torch; print(torch.cuda.is_available())"
```

Dòng cuối phải in `True`. Nếu in `False`, cài PyTorch hợp với driver theo https://pytorch.org/get-started/locally/.

Mỗi lần mở terminal mới, chạy lại `source .venv/bin/activate`.

## 2. Cấu hình và bật Neo4j

```bash
cp .env.example .env
```

Mở `.env`, chỉ cần điền `NEO4J_PASSWORD` (ít nhất 8 ký tự, không dùng dấu cách, dấu ngoặc kép hay `#`). Giữ nguyên `EMBEDDING_MODE=cpu` để dành GPU cho LLM. Không cần API key. Không đưa `.env` lên git.

```bash
./neo4j.sh start
```

Mật khẩu chỉ có tác dụng ở lần bật đầu tiên. Đổi trong `.env` sau đó sẽ không đổi mật khẩu của Neo4j.

## 3. Tách chunk

Mọi lệnh `python -m` từ đây đều chạy trong thư mục `src`.

```bash
cd src
python -m chunking.cli
```

Cả 4 tài liệu phải báo `ĐẠT`, tổng cộng 612 chunk, trong đó 509 chunk lá.

## 4. Tạo vector

```bash
EMBEDDING_MODE=cuda python -m vectorstore.index
```

Kết quả đúng: `Xong: Qdrant có 612 chunk.` Dữ liệu nằm trong thư mục `qdrant_data`, không cần server Qdrant.

## 5. Bật LLM và chạy thử 10 chunk

Cài Ollama và đặt cấu hình. **Đừng bỏ qua `OLLAMA_CONTEXT_LENGTH`**: thiếu nó, Ollama có thể cắt bớt nội dung dài mà không báo.

```bash
curl -fsSL https://ollama.com/install.sh | sh
sudo mkdir -p /etc/systemd/system/ollama.service.d
sudo tee /etc/systemd/system/ollama.service.d/graphrag.conf <<'EOF'
[Service]
Environment="OLLAMA_CONTEXT_LENGTH=16384"
Environment="OLLAMA_NUM_PARALLEL=2"
Environment="OLLAMA_FLASH_ATTENTION=1"
Environment="OLLAMA_KEEP_ALIVE=-1"
EOF
sudo systemctl daemon-reload
sudo systemctl restart ollama
```

`OLLAMA_KEEP_ALIVE=-1` giữ model trong GPU cho đến khi bạn tắt, xem mục "Dùng xong".

Tải model rồi chạy thử. Máy 24 GB thì đổi tên model ở dòng đầu:

```bash
export MODEL=qwen3.6:35b-a3b-q4_K_M
ollama pull $MODEL
time python -m graph.export_csv --urls http://localhost:11434/v1 --model $MODEL --parallel 2 --limit 10
ollama ps
```

`ollama ps` phải ghi `100% GPU`. Nếu có phần CPU thì model vẫn chạy nhưng chậm: đổi `OLLAMA_NUM_PARALLEL` thành 1, khởi động lại Ollama và dùng `--parallel 1`.

Mở `output/graph_csv/csv/relations.csv` và **so với luật** trước khi chạy hết:

- Điều 21 khoản 1: người lao động nói chung khám sức khỏe hằng năm; nhóm nặng nhọc, độc hại... ít nhất 06 tháng một lần.
- Điều 38 khoản 4: ít nhất 1,5 tháng lương, cộng thêm 0,4 tháng cho mỗi 1%; từ 81% trở lên ít nhất 30 tháng.

Dòng có cột `issue` khác trống sẽ bị loại. Cột `issue` trống không có nghĩa là dòng đó đúng. Nếu sai hai chỗ trên thì đừng chạy hết với model này.

## 6. Trích xuất toàn bộ

Bước này lâu nhất. Riêng phần đọc chunk mất khoảng 51 lần thời gian chạy thử, sau đó còn gộp tên và viết báo cáo cụm. Nên chạy trong `tmux` để mất kết nối SSH vẫn không dừng:

```bash
tmux new -s graph
```

Trong cửa sổ tmux, đứng ở thư mục `RAG`:

```bash
source .venv/bin/activate
cd src
export MODEL=qwen3.6:35b-a3b-q4_K_M
python -m graph.export_csv --urls http://localhost:11434/v1 --model $MODEL --parallel 2
```

Thoát tạm bằng `Ctrl+B` rồi `D`, quay lại bằng `tmux attach -t graph`.

Bị ngắt hoặc báo `Có N lỗi` thì chạy lại đúng lệnh đó. Đổi model thì mọi chunk phải làm lại từ đầu.

## 7. Dựng graph

```bash
python -m graph.build_from_csv --check
python -m graph.build_from_csv
```

Lệnh đầu chỉ kiểm tra và viết `output/graph_csv/report.md`: đọc các tên đã gộp, các giá trị mâu thuẫn và các mục bị loại. Lệnh thứ hai **thay toàn bộ graph cũ** của dự án trong Neo4j. Cả hai không gọi LLM, nên bạn có thể sửa CSV rồi chạy lại.

Còn vài chunk chạy mãi vẫn lỗi thì thêm `--allow-partial`; graph sẽ thiếu các chunk đó.

## 8. Kiểm tra

```bash
python -m graph.search "Người lao động bị tai nạn lao động được bồi thường bao nhiêu?"
python -m graph.search "Có những nhóm quy định nào về an toàn lao động?" --global
```

Lệnh in ra điều khoản và quan hệ tìm được, chưa phải câu trả lời.

Muốn xem graph bằng mắt, từ máy cá nhân chạy `ssh -L 7474:localhost:7474 -L 7687:localhost:7687 user@server`, mở http://localhost:7474, đăng nhập `neo4j` với mật khẩu trong `.env`, rồi gõ:

```cypher
MATCH (a:Entity)<-[s:SUBJECT]-(f:Fact)-[o:OBJECT]->(b:Entity) RETURN * LIMIT 50
```

## Dùng xong

```bash
ollama stop $MODEL
../neo4j.sh stop
```

Lệnh đầu trả lại bộ nhớ GPU. Dữ liệu Neo4j vẫn còn cho lần bật sau.

## Chạy trong container, không có Docker hoặc quyền root

Dùng khi server chỉ cho SSH vào một container. Không cần mở cổng ra ngoài, vì mọi thứ gọi nhau qua `localhost`. Làm như các bước ở trên, chỉ thay hai chỗ sau.

Kiểm tra trước: `nvidia-smi` phải thấy GPU, `df -h ~` nên còn khoảng 50 GB.

**Bước 2, thay cho `./neo4j.sh start`.** Điền `NEO4J_PASSWORD` trong `.env` trước, rồi đứng ở thư mục `RAG`:

```bash
mkdir -p ~/tools/jre ~/tools/neo4j
curl -fL "https://api.adoptium.net/v3/binary/latest/21/ga/linux/x64/jre/hotspot/normal/eclipse" | tar -xz -C ~/tools/jre --strip-components=1
curl -fL https://dist.neo4j.org/neo4j-community-5.26.25-unix.tar.gz | tar -xz -C ~/tools/neo4j --strip-components=1
echo 'export JAVA_HOME=~/tools/jre' >> ~/.bashrc
export JAVA_HOME=~/tools/jre
~/tools/neo4j/bin/neo4j-admin dbms set-initial-password "$(sed -n 's/^NEO4J_PASSWORD=//p' .env)"
~/tools/neo4j/bin/neo4j start
```

Lệnh `set-initial-password` chỉ chạy một lần, trước lần bật đầu tiên. Đợi 15 giây rồi chạy `curl -s http://localhost:7474`, phải thấy `neo4j_version`. Tắt bằng `~/tools/neo4j/bin/neo4j stop`. Log nằm trong `~/tools/neo4j/logs/neo4j.log`.

**Bước 5, thay cho phần cài Ollama và `systemctl`:**

```bash
mkdir -p ~/tools/ollama
pip install zstandard
curl -fL https://ollama.com/download/ollama-linux-amd64.tar.zst -o ~/tools/ollama.tar.zst
python -c "import sys,zstandard; zstandard.ZstdDecompressor().copy_stream(sys.stdin.buffer, sys.stdout.buffer)" < ~/tools/ollama.tar.zst | tar -x -C ~/tools/ollama
echo 'export PATH=~/tools/ollama/bin:$PATH' >> ~/.bashrc
export PATH=~/tools/ollama/bin:$PATH
```

Bật Ollama, chạy lại lệnh này mỗi khi container khởi động lại:

```bash
OLLAMA_CONTEXT_LENGTH=16384 OLLAMA_NUM_PARALLEL=2 OLLAMA_FLASH_ATTENTION=1 OLLAMA_KEEP_ALIVE=-1 \
  nohup ollama serve > ~/tools/ollama.log 2>&1 &
```

Nếu thư mục home bị giới hạn dung lượng, thêm `OLLAMA_MODELS=/đường/dẫn/khác` vào đầu lệnh trên. Tắt bằng `pkill -u $USER -x ollama`.

Không có `tmux` thì ở bước 6 chạy nền bằng `nohup`, xem tiến độ bằng `tail -f ~/export.log`:

```bash
nohup python -u -m graph.export_csv --urls http://localhost:11434/v1 --model $MODEL --parallel 2 > ~/export.log 2>&1 &
```

Container có thể bị xóa bất cứ lúc nào, nên xong bước 6 hãy tải `output/graph_csv` về máy mình ngay.

Không cài được Neo4j thì trên server chỉ làm đến `python -m graph.build_from_csv --check`. Sau đó chép `output/graph_csv` về máy có Docker và làm bước 7 ở đó, không cần GPU.

## Đã có CSV từ Kaggle

Không cần LLM: làm bước 1 đến 4, giải nén `graph_csv.zip` vào `output/graph_csv/` (phải có `output/graph_csv/csv/chunks.csv`), rồi làm bước 7 và 8.

Nếu Kaggle chạy dở, giải nén `graph_cache.zip` vào `output/graph_csv/cache/` rồi làm bước 5, 6 với **cùng tên model**. Các chunk đã xong được dùng lại.

## Lỗi thường gặp

| Hiện tượng | Cách xử lý |
|---|---|
| `không dùng được CUDA` | Xem lại bước 1, hoặc bỏ `EMBEDDING_MODE=cuda` ở bước 4 để dùng CPU |
| `No module named graph` | Chưa đứng trong thư mục `src` |
| Không kết nối được Neo4j | Đợi 20 giây sau khi bật. Xem log: `docker logs graphrag-neo4j` |
| Neo4j báo sai mật khẩu | `.env` khác mật khẩu ở lần bật đầu tiên |
| `permission denied` khi gọi Docker | Thêm tài khoản vào nhóm `docker`, rồi đăng nhập lại |
| Qdrant báo thư mục đang được dùng | Đang có chương trình khác mở `qdrant_data`, đợi nó xong |
| LLM hết bộ nhớ hoặc quá thời gian | Dùng `--parallel 1`, thêm `--timeout 1800` |

Đừng dùng `python -m graph.build` với LLM trên máy: lệnh đó không tắt chế độ suy nghĩ của Qwen và không giới hạn độ dài câu trả lời.
