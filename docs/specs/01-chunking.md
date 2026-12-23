# SPEC-CHUNK: Chunking tài liệu luật theo header markdown

| Thuộc tính | Giá trị |
|---|---|
| Trạng thái | Đã triển khai trong `src/chunking/` |
| Ngày | 2026-12-22 |
| Đầu vào | `data/*.md` (4 file) |
| Đầu ra | `output/chunks/<document_id>.jsonl` (cho máy), `output/review/index.html` (cho người kiểm tra) |
| Bước sau dùng kết quả này | Embedding, BM25, dựng graph |

## 1. Tóm tắt

- Đơn vị cơ bản là **Điều**. Điều đủ ngắn thì thành một chunk.
- Điều quá dài thì tách theo **Khoản**. Khoản vẫn quá dài thì tách tiếp theo nhóm **Điểm**.
- Khi tách, chunk lớn vẫn được lưu làm **chunk cha**. Chunk con trỏ về cha (`parent_id`) và trỏ tới chunk liền trước, liền sau (`prev_id`, `next_id`).
- Mỗi chunk mang metadata của file, `chunk_id` và đường dẫn tham chiếu, ví dụ `Chương X > Điều 38 > Khoản 2 > điểm a–b`.
- Chỉ **chunk lá** (không bị tách tiếp) được đem đi embedding. Chunk cha dùng để lấy thêm ngữ cảnh khi trả lời.

**Ngoài phạm vi:** embedding, lưu vào vector DB, dựng graph, trích xuất dẫn chiếu chéo ("theo khoản 1 Điều 37"), chuyển PDF sang markdown, sửa nội dung file nguồn.

## 2. Hiện trạng dữ liệu

Đo trên 4 file trong `data/`. Độ dài tính bằng số từ tách theo khoảng trắng.

| Quan sát | Hệ quả với thiết kế |
|---|---|
| Có 154 Điều; trung vị khoảng 250 từ, dài nhất khoảng 2.000 từ (`atvsld.md`, Điều 35) | Cần tách, nhưng không phải Điều nào cũng tách |
| Điều là `###`, nhưng là `####` khi chương có Mục (`atvsld.md`) | Nhận diện Điều bằng chữ "Điều N." trong header, **không** bằng số dấu `#` |
| Khoản (`1. `) và Điểm (`- a)`) **không phải header** | Chỉ tách theo header thì không đủ; phải đọc cả cấu trúc danh sách |
| Có Điều chứa điểm mà không có khoản (Điều 11, 28, 44 của nội quy) | Cho phép tách thẳng Điều → Điểm |
| Nhãn điểm không đồng nhất: `a)`, `đ)`, `Điểm a:` (`bhxh_2024.md`), `i.`, hoặc không có nhãn | Bộ đọc phải hỗ trợ đủ các dạng này |
| Có nội dung ngoài khoản: bảng trước khoản 1 (`bhxh_2024.md`, Điều 2), phần giải thích sau khoản cuối (nội quy, Điều 30) | Cần chunk riêng cho phần mở đầu và phần cuối |
| Có mục không thuộc Điều nào: lời dẫn dưới tiêu đề, "Lịch sử sửa đổi", "Điều khoản thi hành" | Vẫn phải tạo chunk, không được bỏ |
| **Có số Điều không phải số Điều của luật** (xem mục 3) | Phải đánh dấu để tránh trích dẫn sai |

## 3. Rủi ro cần lưu ý: số Điều nội bộ

Hai file có `content_scope: curated_reference` là bản tổng hợp, không phải nguyên văn luật:

- `bhxh_2024.md`: Điều 1–5 nằm dưới header ghi "TÓM TẮT VDL (ĐÁNH SỐ NỘI BỘ)". Các Điều 42, 43, 45, 50, 59, 141 mới theo số của Luật 41/2024/QH15.
- `DATA_IT_91_2025_356_2025_116_2025.md`: gộp ba văn bản, Điều 1–5 là số của chính file này.

Nếu không phân biệt, hệ thống có thể trả lời "theo Điều 3 Luật BHXH 2024" trong khi đó chỉ là Điều 3 của bản tóm tắt. Vì vậy mỗi chunk có trường `numbering`:

| Điều kiện | `numbering` |
|---|---|
| `content_scope` là `full_text` | `official` |
| `curated_reference` và header chương chứa "THEO SỐ ĐIỀU, KHOẢN CỦA LUẬT" | `official` |
| `curated_reference`, các trường hợp còn lại | `internal` |

Với `internal`, chuỗi `citation` luôn có thêm "(đánh số nội bộ của tài liệu tổng hợp)".

## 4. Quy tắc tách

```mermaid
flowchart TD
    A[File .md] --> B[Đọc front matter và cây header]
    B --> C[Mỗi Điều, hoặc mục không thuộc Điều]
    C --> D{Dài hơn max_words?}
    D -- Không --> L[Chunk lá]
    D -- Có --> E[Lưu làm chunk cha]
    E --> F[Tách xuống cấp kế tiếp: Khoản, Điểm, Tiết]
    F --> D
```

| ID | Quy tắc |
|---|---|
| R01 | Đọc YAML front matter thành metadata file; không đưa vào nội dung chunk. |
| R02 | Dựng đường dẫn Chương > Mục > Điều từ header. Chương và Mục không tạo chunk riêng, chỉ nằm trong `ref_path`. |
| R03 | Điều có độ dài ≤ `max_words` thành một chunk lá. |
| R04 | Điều dài hơn `max_words` được lưu làm chunk cha, sau đó **mỗi khoản thành một chunk con**. Không gộp các khoản ngắn, để tham chiếu luôn chỉ đúng một khoản. |
| R05 | Khoản dài hơn `max_words` cũng thành chunk cha. Các điểm liên tiếp được **gộp thành nhóm** sao cho mỗi nhóm ≤ `max_words`. Không tách mỗi điểm một chunk vì nhiều điểm quá ngắn, như "Bản thân kết hôn: nghỉ 03 ngày". |
| R06 | Một điểm tự nó đã quá dài thì thành chunk cha và tách tiếp theo tiết (`i.`, `ii.`) bằng cách gộp như R05. |
| R07 | Khi không còn cấp danh sách nào: tách ở ranh giới dòng, rồi ranh giới câu. Bảng tách theo hàng; hàng tiêu đề được nhắc lại trong `embed_text`, còn `text` giữ nguyên văn. Không bao giờ cắt giữa câu. |
| R08 | Khi một Điều, khoản hoặc điểm bị tách, phần chữ trước mục con đầu tiên được xử lý như sau: nếu là một dòng kết thúc bằng dấu ":" (**câu dẫn**, như "Thời hạn điều tra… như sau:") thì giữ trong `text` của chunk cha và lặp lại trong `embed_text` của mọi chunk con; còn lại (đoạn văn, bảng) thành chunk con `INTRO`. Phần sau khoản cuối thành chunk con `TAIL`. |
| R09 | Mục không thuộc Điều cũng tạo chunk, theo cùng quy tắc độ dài. |
| R10 | Không chồng lấn (overlap) giữa các chunk. Ngữ cảnh được bù bằng `embed_text` và các liên kết. |

**`max_words` mặc định: 260**, chọn theo giới hạn 512 token của `multilingual-e5-small` (cấu hình được). Độ dài tính trên nội dung, không gồm dòng header. Kết quả trên dữ liệu thật:

| `max_words` | Điều phải tách | Khoản phải tách | Số chunk lá |
|---|---|---|---|
| 200 | 98 | 36 | 615 |
| **260** | **74** | **27** | **509** |
| 300 | 58 | 23 | 459 |
| 400 | 42 | 7 | 389 |

Hai model embedding có sẵn trong cache máy (`multilingual-e5-small`, `vietnamese-embedding`) giới hạn 512 token. Đo bằng tokenizer của `multilingual-e5-small`: với 300 từ, **2/459 chunk vượt 512 token** (dài nhất 570); với 260 từ thì không chunk nào vượt (509 chunk, dài nhất 498). Cần đo lại khi chốt model.

## 5. Cấu trúc một chunk

| Trường | Kiểu | Ý nghĩa |
|---|---|---|
| `chunk_id` | string | Mã duy nhất, xem mục 6 |
| `level` | string | `section`, `dieu`, `khoan`, `diem`, `tiet`, `intro`, `tail`, `part` |
| `is_leaf` | bool | `true` thì đem đi embedding |
| `parent_id` | string / null | Chunk lớn hơn chứa chunk này; `null` với Điều và mục |
| `child_ids` | string[] | Các chunk con theo thứ tự; rỗng nếu là lá |
| `prev_id`, `next_id` | string / null | Chunk liền kề **có cùng cha**. Với Điều và mục: liền kề trong cùng file |
| `ref_path` | object[] | Đường dẫn có cấu trúc: loại, số, tiêu đề |
| `citation` | string | Đường dẫn dạng chữ để hiển thị cho người dùng |
| `numbering` | string | `official` hoặc `internal` |
| `text` | string | Nguyên văn từ file nguồn |
| `lead_text` | string | Câu dẫn của chunk cha, được nhắc lại trong `embed_text` của các con; rỗng nếu không có |
| `embed_text` | string | Ngữ cảnh (tên văn bản, chương, tiêu đề Điều, câu dẫn của khoản) + `text` |
| `word_count` | int | Số từ của `text` |
| `source` | object | Tên file, dòng đầu, dòng cuối |
| `file_metadata` | object | Toàn bộ front matter: `document_id`, `title`, `so_hieu`, `effective_date`, `status`… |

`embed_text` cần thiết vì chunk con tách riêng sẽ mất nghĩa. Ví dụ "a) Không quá 04 ngày đối với tai nạn lao động làm bị thương nhẹ" không cho biết đây là thời hạn điều tra; thông tin đó nằm ở câu dẫn của khoản 6.

## 6. Quy tắc đặt `chunk_id`

Dạng `<document_id>__<cấp>__<cấp>…`, sinh từ vị trí pháp lý nên chạy lại cho cùng kết quả:

| Thành phần | Dạng | Ví dụ |
|---|---|---|
| Điều | `D<số>` | `LAW_ATVSLD_2015__D35` |
| Khoản | `K<số>` | `LAW_ATVSLD_2015__D35__K9` |
| Nhóm điểm | `P_<đầu>-<cuối>` | `VDL_NOIQUY_2026_08__D38__K2__P_a-b` |
| Nhóm tiết | `T_<đầu>-<cuối>` | `VDL_NOIQUY_2026_08__D38__K1__T_i-iv` |
| Mở đầu, phần cuối | `INTRO`, `TAIL` | `VDL_NOIQUY_2026_08__D30__TAIL` |
| Mục không thuộc Điều | `S<thứ tự>` | `VDL_NOIQUY_2026_08__S01` |
| Phần không có nhãn | `X<thứ tự>` | `DATA_IT_2025_2026__D1__X01` |

- Nhóm chỉ có một điểm ghi `P_c`. Điểm `đ` ghi `dd` để ID chỉ gồm ký tự ASCII.
- Tiền tố `P_` và `T_` giúp phân biệt điểm `i)` với tiết `i.`.
- Đổi `max_words` có thể đổi ID của nhóm điểm và nhóm tiết. ID của Điều và Khoản không đổi, nhưng một Khoản có thể xuất hiện hoặc biến mất tùy Điều có bị tách hay không.

## 7. Ví dụ: Điều 38 của nội quy (1.650 từ), với `max_words = 300`

```text
D38                           cha
├── K1                        cha (> 300 từ)
│   ├── T_i-iv                lá
│   └── T_v                   lá
├── K2                        cha (962 từ)
│   ├── P_a-b                 lá (254 từ)
│   ├── P_c                   lá (112 từ)
│   ├── P_d                   cha (353 từ), tách tiếp theo tiết i…x
│   └── P_e-h                 lá (236 từ)
└── K3                        cha (> 300 từ), tách theo nhóm điểm
```

Chunk `P_c`, đã rút gọn nội dung:

```json
{
  "chunk_id": "VDL_NOIQUY_2026_08__D38__K2__P_c",
  "level": "diem",
  "is_leaf": true,
  "parent_id": "VDL_NOIQUY_2026_08__D38__K2",
  "child_ids": [],
  "prev_id": "VDL_NOIQUY_2026_08__D38__K2__P_a-b",
  "next_id": "VDL_NOIQUY_2026_08__D38__K2__P_d",
  "ref_path": [
    {"type": "chuong", "number": "X", "title": "QUY ĐỊNH TÀI CHÍNH"},
    {"type": "dieu", "number": "38", "title": "Quy định công tác phí"},
    {"type": "khoan", "number": "2", "title": "Quy định công tác trong nước"},
    {"type": "diem", "number": "c", "title": "Phụ cấp tiền ăn"}
  ],
  "citation": "Nội quy Công ty TNHH Van der Leun Việt Nam (01082026_NQLD_VDL), Chương X > Điều 38 > Khoản 2 > điểm c",
  "numbering": "official",
  "text": "- c) **Phụ cấp tiền ăn:**\n  - i. Đối với tất cả người lao động (trừ Giám đốc Công ty): 250,000 đồng/ngày. …",
  "embed_text": "Nội quy Công ty TNHH Van der Leun Việt Nam > Chương X. Quy định tài chính > Điều 38. Quy định công tác phí > Khoản 2. Quy định công tác trong nước\n- c) **Phụ cấp tiền ăn:** …",
  "word_count": 112,
  "source": {"file": "quy_dinh_nhan-vien.md", "start_line": 585, "end_line": 588},
  "file_metadata": {"document_id": "VDL_NOIQUY_2026_08", "so_hieu": "01082026_NQLD_VDL", "effective_date": "2026-08-01", "…": "…"}
}
```

Khi dựng graph, `parent_id` có thể thành cạnh `PART_OF` và `next_id` thành cạnh `NEXT`.

## 8. Xử lý lỗi

| Tình huống | Xử lý |
|---|---|
| Thiếu front matter, hoặc thiếu `document_id` | Báo lỗi kèm tên file, không ghi output cho file đó |
| Trùng số Điều | Báo lỗi kèm ID và số dòng, không tự thêm hậu tố |
| Số khoản nhảy hoặc lặp trong một Điều | Cảnh báo, vẫn xử lý; khoản/điểm/tiết lặp (trích luật khác, biểu mẫu) thêm hậu tố `_2`, `_3` theo thứ tự xuất hiện |
| Header `Khoản N` | Là mốc khoản của Điều đang đọc. Điều có header này thì dòng `1.` khác không mở khoản mới. Số khoản chỉ có trong header thì luôn tách khoản để không mất số |
| Điểm `a)` và tiết `i.` cùng mức thụt lề | Tiết và gạch đầu dòng đứng sau một điểm thuộc về điểm đó |
| Header không nhận ra là Chương, Mục hay Điều | Coi là mục (`section`), ghi cảnh báo |
| Một câu đơn dài hơn `max_words` | Giữ nguyên câu, ghi cảnh báo |

Lệnh chạy trả mã khác 0 nếu có ít nhất một file lỗi.

## 9. Tiêu chí nghiệm thu

| ID | Kiểm tra trên 4 file thật | Kỳ vọng |
|---|---|---|
| AC01 | Đếm số Điều khác nhau trong output | 154: atvsld 93, nội quy 45, bhxh 11, DATA_IT 5 |
| AC02 | **Không mất nội dung:** ghép `text` của các chunk lá và câu dẫn của các chunk cha theo thứ tự, so với thân file nguồn sau khi bỏ header và khoảng trắng | Trùng khớp, không thiếu, không lặp |
| AC03 | Độ dài chunk lá | Đều ≤ `max_words`, trừ câu đơn có cảnh báo |
| AC04 | Liên kết | Mọi ID được trỏ tới đều tồn tại; `A.next_id = B` khi và chỉ khi `B.prev_id = A`; quan hệ cha con khớp hai chiều |
| AC05 | Điều nằm dưới Mục (`atvsld.md`, Điều 35) | `ref_path` có Chương III, Mục 1, Điều 35 |
| AC06 | Điều 38 của nội quy với `max_words=300` | Khoản 2 có đúng bốn con như mục 7 |
| AC07 | Điều 28 của nội quy (có điểm, không có khoản) | Tách theo nhóm điểm, ID không có `K` |
| AC08 | Điều 30 của nội quy | Phần "Giải thích từ ngữ" nằm trong `D30__TAIL`, không dính vào khoản 10 |
| AC09 | `bhxh_2024.md`, Điều 3 và Điều 42 | Điều 3 là `internal`, Điều 42 là `official` |
| AC10 | Chạy hai lần liên tiếp | Output giống hệt nhau |
| AC11 | File thử không có `document_id` | Mã thoát khác 0, có tên file trong lỗi, không có output của file đó |

AC02 và AC04 quan trọng nhất: chunk mất nội dung hoặc sai liên kết sẽ gây lỗi âm thầm ở các bước sau.

## 10. Cách chạy và kiểm tra

Cần Python 3 và PyYAML.

```bash
cd src
python -m chunking.cli                    # đọc ../data, ghi ../output
python -m chunking.cli --max-words 300    # đổi giới hạn, mặc định 260
cd .. && python -m unittest discover tests
```

Mở `output/review/index.html` để đối chiếu file gốc với chunk. File nào không đạt kiểm tra tự động thì không có JSONL, nhưng vẫn có trang review để xem lỗi (trừ khi không đọc được front matter hoặc bị trùng mã).

| File | Việc |
|---|---|
| `src/chunking/parser.py` | Đọc markdown thành cây Chương > Mục > Điều > Khoản > Điểm > Tiết |
| `src/chunking/chunker.py` | Áp dụng quy tắc tách, gán ID và liên kết |
| `src/chunking/validate.py` | Đối chiếu kết quả với file gốc (AC01–AC04) |
| `src/chunking/report.py`, `review.css`, `review.js` | Tạo trang review |
| `src/chunking/cli.py` | Lệnh chạy |
| `tests/test_chunking.py` | Test cho AC01–AC11 và các trường hợp biên |

## Lưu ý cho bước dựng graph

Trong `bhxh_2024.md`, chunk `LAW_BHXH_2024__D2` là Điều 2 **nội bộ** (tỷ lệ đóng), còn "Điều 2 khoản 1 điểm a" trong các Điều 42, 43, 50, 141 chỉ Điều 2 của **luật**, vốn không có trong file. Khi nối dẫn chiếu, không nối từ chunk `official` sang chunk `internal` chỉ vì trùng số Điều.

## 11. Câu hỏi cần chốt

| # | Câu hỏi | Đề xuất | Ảnh hưởng nếu đổi |
|---|---|---|---|
| Q1 | Dùng model embedding nào? (đổi được trong `.env`) | **Đã chốt 2026-12-22:** `multilingual-e5-small`, 260 từ. Khi đổi model: chạy `python -m embedding.cli` để đo lại | Đổi `max_words`, có thể phải chunk lại |
| Q2 | Có index mục "Lịch sử sửa đổi" của nội quy không? Mục này lặp lại nội dung các Điều và có thể lấn át Điều gốc khi tìm kiếm | Vẫn tạo chunk với `level = section`, để bước index quyết định lọc | Chỉ ảnh hưởng bước index |
