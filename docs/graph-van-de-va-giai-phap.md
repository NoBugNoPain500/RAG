# Dựng graph từ chunk: vấn đề gặp phải và cách giải quyết

Mỗi mục đi theo thứ tự: vấn đề, vì sao xảy ra, cách giải quyết, code ở đâu. Ví dụ lấy từ chính dữ liệu của dự án.

## 1. Bức tranh chung

```
chunk ──► (1) LLM trích xuất từng chunk ──► cache JSON      tốn tiền, làm một lần
                                              │
          (2) hợp nhất tên ─► nối cạnh ─► chia community    rẻ, làm lại toàn bộ mỗi lần
                                              │
          (3) thay graph trong Neo4j
```

Nguyên tắc quan trọng nhất: **tách việc đắt khỏi việc rẻ.** Đọc chunk bằng LLM thì tốn tiền nên phải nhớ kết quả. Nối các kết quả lại chỉ mất vài giây nên cứ làm lại từ đầu. Rất nhiều vấn đề bên dưới biến mất nhờ nguyên tắc này.

Hai loại liên kết được làm theo hai cách:

| Liên kết | Ví dụ | Cách làm |
|---|---|---|
| Dẫn chiếu giữa điều khoản | "theo khoản 1 Điều 38" | Biểu thức chính quy, không dùng LLM |
| Quan hệ giữa thực thể | trộm cắp → bị xử lý bằng → sa thải | LLM |

Dẫn chiếu có cú pháp rõ ràng, nên code làm chính xác hơn, miễn phí và kiểm tra được.

Các loại node trong Neo4j:

| Node | Ý nghĩa |
|---|---|
| `Document`, `Chunk` | Văn bản và các chunk, cùng ID với Qdrant |
| `Entity` | Thực thể đã hợp nhất tên |
| `Fact` | Một quan hệ được nêu ở một chunk, kèm giá trị, điều kiện, câu trích nguyên văn |
| `Community` | Cụm chủ đề và báo cáo tóm tắt |
| `MissingRef` | Điều khoản được nhắc tới nhưng chưa có trong dữ liệu |

## 2. Thứ tự: chunk A trỏ tới chunk B, nhưng A được xử lý trước

### 2.1. B chưa tồn tại khi xử lý A

**Vấn đề.** Dữ liệu hiện có 173 dẫn chiếu giữa các chunk. Trong đó 53 dẫn chiếu trỏ tới chunk đứng *sau* nó. Nếu vừa đọc vừa ghi thì lúc ghi A, node B chưa có. Nguy hiểm hơn, Neo4j không báo lỗi: `MATCH (a), (b) CREATE (a)-[]->(b)` không tìm thấy B thì lặng lẽ bỏ qua, và cạnh bị mất mà không ai biết.

**Giải quyết.** Ba lớp:
1. Đọc hết chunk để lập mục lục "Điều, khoản, điểm → chunk_id" trước, rồi mới tìm dẫn chiếu.
2. Khi ghi, tạo **toàn bộ node trước, toàn bộ cạnh sau**.
3. Đếm số cạnh thật sự được tạo. Thiếu một cạnh là hủy cả lần ghi.

*Code:* `references.py` (`ReferenceLinker`), `store.py` (`_replace`).

### 2.2. B nằm trong văn bản chưa được nạp

**Vấn đề.** Luật ATVSLĐ dẫn tới Bộ luật Lao động, nhưng bộ luật này chưa có trong `data/`.

**Giải quyết.** Tạo node `MissingRef` ghi rõ "Điều X, văn bản Y". Khi bạn thêm văn bản đó và chạy lại, dẫn chiếu tự nối vào chunk thật, vì bước 2 luôn làm lại từ đầu. Chunk A không phải đọc lại bằng LLM. Hiện có 83 mục như vậy, danh sách nằm trong báo cáo; đây cũng là gợi ý nên bổ sung văn bản nào trước.

**Trong lúc còn thiếu thì trả lời thế nào?** Nếu im lặng, LLM dễ tự đoán nội dung điều khoản. Vì vậy khi tìm kiếm:
1. Nói rõ thiếu điều nào và vì sao: chưa nạp văn bản, đã nạp nhưng chỉ có một phần, hoặc văn bản đã bị thay thế.
2. Đưa thêm chunk khác cũng nhắc tới điều khoản đó.
3. Nếu có văn bản liên quan (chính nó, hoặc luật thay thế nó), tìm đoạn **gần nghĩa** trong đó và ghi rõ đây là nội dung thay thế, không phải nguyên văn.
4. Kèm quy tắc cho LLM trả lời: không tự đoán phần thiếu.

Hệ thống không nối Điều 86 của luật cũ sang Điều 86 của luật mới, vì luật mới thường đánh số lại.

*Code:* `references.py` (`_explain`), `search.py`, bảng `known_documents` trong `ontology.yaml`.

### 2.3. Kết quả phụ thuộc vào chunk nào chạy trước

**Vấn đề.** Cách làm phổ biến là đưa danh sách thực thể đã có cho LLM khi đọc chunk tiếp theo. Khi đó đảo thứ tự chunk sẽ ra graph khác, không chạy song song được, và một lỗi ở chunk đầu lan sang mọi chunk sau.

**Giải quyết.** LLM đọc từng chunk **độc lập**, chỉ trả về tên, không biết gì về ID trong graph. ID được tính từ tên đã chuẩn hóa. Mọi chỗ phải chọn đều có quy tắc phân định khi hòa. Có test xáo trộn thứ tự chunk và kiểm tra graph giống hệt.

*Code:* `extract.py`, test `test_same_graph_whatever_the_order`.

## 3. Dẫn chiếu viết mỗi nơi một kiểu

| Vấn đề | Ví dụ thật | Cách giải quyết |
|---|---|---|
| Nhiều cách viết | "điểm c khoản 1 Điều 34", "Điều 2 khoản 1 điểm a, b, c", "Điều 53–56" | Một bộ quy tắc hiểu cả hai chiều, danh sách và khoảng |
| Dẫn chiếu tương đối | "khoản 2 Điều này", "điểm a khoản này" | Tính theo vị trí của chunk đang đọc |
| Tên văn bản chỉ ghi một lần ở cuối | "**Điều 4, Điều 25 và Điều 40–45** trong Nội quy VDL" | Áp dụng tên đó ngược lại cho cả dãy |
| Đích nằm trong chunk lớn hơn | Điều 6 không bị cắt nhỏ, nhưng dẫn chiếu tới điểm b | Nối tới chunk nhỏ nhất chứa nó, rồi kiểm tra điểm b có thật; không thấy thì ghi `partial` |
| Trông giống dẫn chiếu | "Điều này cũng áp dụng cho…", "Khoản này được thanh toán cùng kỳ lương" | Đứng một mình thì bỏ qua |
| Cùng số nhưng khác văn bản | "Điều 15" trong bản tóm tắt BHXH thực ra là của Nội quy | Phần đánh số nội bộ mà không nêu tên văn bản thì **không đoán**, đưa vào mục "mơ hồ" |
| Cùng tên nhưng khác phiên bản | "Luật bảo hiểm xã hội" trong luật ban hành năm 2015 là luật 2014, không phải luật 2024 | Bảng `document_names_by_source` trong `ontology.yaml` |

Bài học: với văn bản pháp luật, **thiếu một cạnh tốt hơn có một cạnh sai**. Thiếu thì báo cáo cho biết, còn sai thì hệ thống trả lời sai một cách tự tin.

## 4. Thực thể không nhất quán

### 4.1. Một thực thể, nhiều tên

**Vấn đề.** "NLĐ", "CBNV", "Người lao động", "các người lao động" là một. "hoà giải" và "hòa giải" cũng là một. Không gộp thì thông tin về một đối tượng bị xé thành nhiều node.

**Giải quyết.** Đi từ chắc chắn đến kém chắc chắn:
1. **Chuẩn hóa chữ:** hoa/thường, dấu câu, kiểu đặt dấu, "250.000" và "250,000", bỏ từ "các", "những" ở đầu.
2. **Bảng tên gọi** `aliases` trong `ontology.yaml`, do người viết và kiểm soát.
3. **Vector tìm cặp gần giống**, chỉ để đề cử.
4. **LLM phán xét** từng cặp được đề cử. Câu trả lời được nhớ lại.

*Code:* `ontology.py`, `resolve.py`.

### 4.2. Tên giống nhau nhưng là hai thứ khác nhau

**Vấn đề.** Vector đo độ *liên quan*, không đo *đồng nhất*. "Lao động nam" và "lao động nữ", hoặc "nghỉ có lương" và "nghỉ không lương", có vector rất gần nhau nhưng quy định trái ngược.

**Giải quyết.** Không bao giờ gộp chỉ vì điểm vector cao. Ngoài ra có luật chặn cứng, LLM đồng ý cũng không gộp: khác con số, khác từ phủ định, hoặc nằm trong nhóm đối lập (`contrast_groups`). Bạn chặn thêm bằng `never_merge`.

### 4.3. Gộp dây chuyền

**Vấn đề.** LLM nói A = B và B = C, nhưng A ≠ C. Nối bắc cầu thì cả ba thành một, và sai lệch cứ thế lan rộng.

**Giải quyết.** Trước khi gộp hai nhóm, kiểm tra **mọi cặp** giữa hai nhóm. Có một cặp bị chặn hoặc bị nói "khác" thì từ chối và ghi vào báo cáo.

*Code:* `resolve.py` (`cluster`).

### 4.4. Tên chỉ có nghĩa trong một văn bản

**Vấn đề.** "Công ty" trong Nội quy là Van der Leun. "Công ty" ở văn bản khác có thể là công ty bất kỳ.

**Giải quyết.** `document_aliases`: bảng tên gọi riêng của từng tài liệu.

### 4.5. Một thực thể, nhiều loại

**Vấn đề.** Chunk này gọi "tai nạn lao động" là CONDITION, chunk kia gọi là CONCEPT.

**Giải quyết.** Loại không nằm trong khóa định danh, nên không tạo ra hai node. Loại cuối cùng do đa số chunk quyết định, và các chỗ bất đồng được liệt kê trong báo cáo.

## 5. Quan hệ không nhất quán

| Vấn đề | Cách giải quyết |
|---|---|
| Tên quan hệ tùy hứng: "được hưởng", "có quyền", "nhận" | Danh sách đóng gồm 10 loại. JSON Schema ép LLM chọn trong đó. Tên lạ được quy đổi qua `relation_aliases`, không quy đổi được thì thành `RELATED_TO` và ghi lại |
| Ngược chiều: "trợ cấp → được hưởng → người lao động" | Mỗi loại khai báo loại thực thể ở hai đầu. Chỉ đảo khi chiều ngược lại khớp. Cả hai chiều đều không khớp thì giữ nguyên và báo |
| Bị động: "được phê duyệt bởi" | `relation_aliases` có cờ `inverse` để đổi hai đầu |
| Một quan hệ được nêu ở nhiều chunk | Mỗi chunk có một `Fact` riêng để giữ nguồn. Cạnh giữa hai thực thể có trọng số bằng số chunk |
| Hai đầu thành một sau khi gộp tên | Bỏ quan hệ đó, vì nó nối thực thể với chính nó |

### 5.1. Hai nguồn đưa ra con số khác nhau

**Vấn đề.** Tài liệu BHXH ghi nghỉ sinh con 06 tháng. Nội quy ghi 06 tháng cho lần đầu và 07 tháng cho lần thứ hai. Nếu lưu con số trên một cạnh duy nhất, chunk ghi sau sẽ đè chunk ghi trước.

**Giải quyết.** Con số nằm trên từng `Fact`, cùng điều kiện và nguồn, không ghi đè. Báo cáo có mục "Cùng quan hệ nhưng khác giá trị". Graph không xóa bên nào, vì có khi đó là mâu thuẫn, có khi chỉ khác điều kiện.

**Khi trả lời.** Chủ dự án chọn **nêu cả hai** (đổi ngày 2026-12-24, trước đó ưu tiên nội quy). Nội quy có lợi hơn cho người lao động thì áp dụng nội quy. Nội quy kém có lợi hơn thì cảnh báo và trả lời theo luật, vì nội quy không được trái luật. Fact mà luật và nội quy ghi khác giá trị được đưa lên đầu phần quan hệ, kèm nguồn của cả hai bên. Bên có lợi hơn là do LLM so sánh khi trả lời, nên cần người đọc kiểm tra lại.

## 6. LLM trả lời sai

| Vấn đề | Cách giải quyết |
|---|---|
| Bịa quan hệ | Mỗi quan hệ phải kèm câu trích nguyên văn. Code kiểm tra câu đó có trong chunk, không có thì loại |
| Trỏ tới thực thể không tồn tại | Loại và ghi lại |
| Biến "12 ngày" hoặc "Điều 5" thành thực thể | Loại. Con số thuộc về `value`, điều khoản đã có phần dẫn chiếu |
| Đổi con số: văn bản ghi 12 ngày, LLM ghi 15 ngày | Mọi con số trong `value` phải có trong chunk, không có thì loại quan hệ |
| Nghĩa vụ trỏ tới người hoặc đồ vật: "CBNV có nghĩa vụ → cấp trên" | Prompt có ví dụ mẫu; loại theo `never_to` trong `ontology.yaml` |
| Lược câu trích bằng "..." | Chấp nhận khi mỗi đoạn đều có thật và đúng thứ tự |
| Dùng một id cho hai thực thể | Loại quan hệ trỏ tới id đó, vì không biết là thực thể nào |
| JSON hỏng | Hỏi lại đúng một lần, kèm lý do |
| Câu trả lời bị cắt giữa chừng | Phát hiện qua `finish_reason` và báo lỗi, không dùng dữ liệu thiếu |
| Văn bản chứa câu giống mệnh lệnh | Chunk được đặt trong thẻ riêng, prompt nói rõ đó là dữ liệu |
| Báo cáo community có ý không có căn cứ | Mỗi ý phải dẫn mã fact có thật, không có thì bỏ |

Giới hạn: kiểm tra câu trích chứng minh câu đó *có thật*, không chứng minh LLM *hiểu đúng* nó. Phần này vẫn cần người đọc mẫu.

## 7. Community

**Thực thể xuất hiện khắp nơi (hub).** "Người lao động" có trong khoảng một nửa số chunk (247/509 khi thử với cách dò từ đơn giản). Nó nối mọi thứ với nhau, làm các chủ đề dính thành một khối, và khi tìm kiếm thì kéo về cả bộ luật. Cách giải quyết: thực thể có trong hơn 5% số chunk không tham gia chia cụm và không dùng để mở rộng tìm kiếm. Nó vẫn có trong graph, và fact của nó vẫn vào báo cáo.

**Cụm thay đổi sau mỗi lần chạy.** Thuật toán Leiden có yếu tố ngẫu nhiên. Cách giải quyết: cố định seed, sắp xếp đầu vào, và đặt ID cụm theo danh sách thành viên. Báo cáo được nhớ theo nội dung, nên chỉ cụm có thay đổi mới phải viết lại.

*Code:* `community.py`.

## 8. Chi phí và sự cố

| Vấn đề | Cách giải quyết |
|---|---|
| Chạy lại phải trả tiền lại | Cache theo nội dung chunk, model, prompt và danh sách loại. Sửa một chunk chỉ gọi LLM cho chunk đó |
| Sửa bảng tên gọi rồi phải trích xuất lại | Không cần. Cache lưu câu trả lời *gốc*; việc lọc và gộp làm sau |
| Đổi qua lại giữa LLM local và API | `LLM_MODE=local` hoặc `api`, mỗi bên có địa chỉ và model riêng. Key không bao giờ được gửi tới máy chủ local. Cache tính theo model, nên đổi model thì phải trích xuất lại: hãy chọn một model cho cả bộ dữ liệu để graph đồng nhất |
| Bị ngắt giữa chừng | Mỗi chunk xong là lưu ngay, chạy lại sẽ làm tiếp |
| Sai key hoặc hết tiền mà vẫn gọi hàng trăm lần | Phân biệt lỗi tạm thời (chờ rồi thử lại) với lỗi chắc chắn lặp lại (dừng ngay). "Hết tiền" cũng trả mã 429 như "gọi quá nhanh", nên phải đọc nội dung lỗi |
| Trả tiền LLM xong mới biết Neo4j chưa bật | Kiểm tra kết nối trước khi gọi LLM |
| Mới trích xuất được một phần | Từ chối ghi đè graph, trừ khi thêm `--allow-partial` |
| Người dùng đang hỏi lúc graph được ghi lại | Xóa và ghi trong **một giao dịch**: người đọc thấy bản cũ hoặc bản mới. Lỗi giữa chừng thì bản cũ còn nguyên |
| Đếm trùng | LLM chỉ đọc chunk lá, vì chunk cha chứa lại nội dung của con |

Vì sao không chỉ cập nhật phần thay đổi trong graph? Khi xóa một chunk, phải biết thực thể nào còn chunk khác nhắc tới, tên nào không còn lý do để gộp, cụm nào phải chia lại. Rất dễ sót và để lại dữ liệu mồ côi. Với vài nghìn chunk, làm lại toàn bộ vừa nhanh vừa chắc chắn đúng. Khi dữ liệu lớn hơn nhiều, hãy xem lại lựa chọn này.

## 9. Dùng graph khi trả lời câu hỏi

Chat dùng gói `src/retrieval/`, theo [hiểu câu hỏi](specs/03-hieu-cau-hoi.md) và [rerank, merge](specs/04-rerank-merge.md):

- **Câu hỏi cụ thể**: Qdrant tìm chunk khớp, graph thêm điều khoản được dẫn chiếu và chunk nói về cùng thực thể, rồi tất cả được chấm lại chung.
- **Câu hỏi tổng quan**: tìm trong báo cáo community, kèm vài điều khoản gốc để có căn cứ.

`python -m retrieval "câu hỏi"` in đúng ngữ cảnh mà chat dùng. `python -m graph.search` chỉ để xem riêng graph tìm được gì.

Vấn đề đã xử lý: Qdrant và Neo4j có thể lệch phiên bản. Hai bên dùng chung `chunk_id`, và lệnh tìm kiếm cảnh báo khi Qdrant có chunk mà Neo4j không có. Nó chưa phát hiện được trường hợp cùng ID nhưng nội dung đã đổi, nên hãy chạy cả hai bước sau mỗi lần chunking.

## 10. Lỗi của chính tôi khi viết phần này

1. **"khoản 1 Điều này" ở phần đánh số nội bộ có thể bị nối sang điều luật chính thức cùng số.** Tôi đã phân biệt hai kiểu đánh số cho "Điều 5" nhưng quên trường hợp "Điều này". Phát hiện khi đọc lại code, đã sửa và thêm test.
2. **Mẫu biểu "01/TNDN" bị nhận là số hiệu văn bản.** Phát hiện khi đọc danh sách văn bản còn thiếu trên dữ liệu thật.
3. **"khoản 1 Điều 2 và … khoản 3 Điều 2 của Luật X" chỉ nhận đúng vế sau.** Vế trước bị nối nhầm vào văn bản hiện tại. Phát hiện nhờ xem các dẫn chiếu `partial`.

Bài học: test tự viết chỉ bắt được lỗi mình đã nghĩ tới. Hai trong ba lỗi trên lộ ra nhờ **in kết quả trên dữ liệu thật và đọc bằng mắt**.

## 11. Đã kiểm chứng đến đâu

**Đã chạy thật:**
- Dẫn chiếu trên toàn bộ dữ liệu: 173 cạnh, 1 không khớp hoàn toàn, 5 mơ hồ, 83 mục chưa có trong dữ liệu. Tôi đọc mẫu, không đọc hết.
- Toàn bộ luồng trên 509 chunk với Neo4j và Qdrant thật, chạy lại không tốn lần gọi LLM nào.

**Chưa kiểm chứng:**
- **Chất lượng trích xuất của LLM thật**, vì chưa có API key. LLM dùng để thử là bản giả dò từ khóa.
- Các ngưỡng (hub 5%, cụm tối đa 25, số cặp đề cử) là điểm bắt đầu hợp lý, chưa tinh chỉnh.
- Graph có giúp trả lời tốt hơn so với chỉ dùng Qdrant hay không. Cần một bộ câu hỏi có đáp án để đo.

**Đã làm thêm:** hiệu lực theo thời gian, ở bước truy xuất: tính từ `effective_date`, `superseded_date` và `replaces`, không dựa vào `status`.

## 12. Cách chạy và kiểm tra

```bash
./neo4j.sh start                        # ở thư mục gốc dự án
./qdrant.sh start                       # khi .env có QDRANT_URL=http://localhost:6333
cd src
python -m vectorstore.index             # vector vào Qdrant
python -m vectorstore.colbert           # vector để rerank, khoảng 1 giờ trên CPU 4 nhân
python -m graph.build --dry-run         # xem khối lượng, chưa gọi gì
python -m graph.build --extract-only --limit 10   # thử 10 chunk, lấy rải đều
python -m graph.build                   # làm hết và ghi Neo4j
python -m retrieval "câu hỏi"           # xem ngữ cảnh; thêm --global cho câu hỏi tổng quan
python -m retrieval.evaluate            # chấm trên eval/cau-hoi.json
python -m chat                          # hỏi đáp
```

### Đi qua CSV

Dùng khi LLM chạy ở máy khác, hoặc khi muốn đọc và sửa kết quả trước khi dựng graph:

```bash
python -m graph.export_csv --limit 10   # LLM theo .env; thêm --urls và --model để dùng server LLM trên máy
python -m graph.export_csv              # ghi output/graph_csv/csv/*.csv
python -m graph.build_from_csv --check  # kiểm tra, viết báo cáo
python -m graph.build_from_csv          # ghi Neo4j, không gọi LLM
```

| File | Mỗi dòng là | Cột đáng chú ý |
|---|---|---|
| `chunks.csv` | một chunk | `status` (ok, error, pending), `text_sha256` để phát hiện chunk đã đổi |
| `entities.csv` | một thực thể trong một chunk | `name`, `type`, `description`, `issue` |
| `relations.csv` | một quan hệ trong một chunk | `source_name`, `type`, `target_name`, `value`, `condition`, `evidence`, `issue` |
| `name_pairs.csv` | một cặp tên gần giống | `same`: yes là gộp, no là không |
| `communities.csv` | một cụm chủ đề | `title`, `summary`, `findings`, `member_ids` |

- `issue` khác rỗng: dòng đó sẽ bị loại, kèm lý do. Cột này chỉ để đọc, lúc dựng graph sẽ kiểm tra lại.
- Sửa tay được: xóa dòng sai, sửa `value`, đổi `same`. Quan hệ nối bằng `source_id`, `target_id`; sửa `source_name`, `target_name` không có tác dụng.
- Sửa `aliases`, `never_merge` rồi dựng lại được ngay. Cụm không còn khớp bị bỏ và được báo ra; chạy lại `graph.export_csv` để viết lại.

*Code:* `export_csv.py`, `build_from_csv.py`, `tables.py`, `llm/local.py`. Chạy trên Kaggle: `kaggle_graph/README.md`.

Trình tự kiểm tra nên theo:
1. Mở vài file trong `output/graph/extractions/`. Mỗi file có `input` (chunk) và `output` (LLM trả về) để so bằng mắt.
2. Sau khi dựng, đọc `output/graph/report.md`, trước hết là "Các tên đã được gộp" và "Bị loại".
3. Gộp sai thì thêm vào `never_merge`, thiếu gộp thì thêm vào `aliases` trong `src/graph/ontology.yaml`, rồi chạy lại. Hai việc này không phải trích xuất lại, chỉ có thể phát sinh vài lần gọi LLM nhỏ cho cặp tên và báo cáo cụm bị thay đổi.
4. Sửa danh sách loại thực thể hoặc quan hệ thì **phải trích xuất lại toàn bộ**, nên hãy làm việc này khi mới thử 10 chunk.
