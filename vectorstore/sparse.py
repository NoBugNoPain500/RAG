"""Vector từ khóa kiểu BM25. Qdrant tự nhân thêm IDF khi tìm kiếm.

Tiếng Việt viết rời từng âm tiết, nên ngoài từng âm tiết còn lấy cặp liền nhau:
"thai sản" khớp cả cụm chứ không chỉ khớp lẻ "thai" và "sản".
"""
import hashlib
import re
import unicodedata
from collections import Counter

TOKEN = re.compile(r"\d+(?:[.,/]\d+)*|[^\W_]+")
K1, B, AVERAGE_LENGTH = 1.2, 0.75, 300  # độ dài tính cả cặp âm tiết


def tokenize(text):
    text = unicodedata.normalize("NFC", text).lower()
    # 250,000 và 250.000 là cùng một số.
    words = [w.replace(",", ".") if w[0].isdigit() else w for w in TOKEN.findall(text)]
    return words + [f"{a} {b}" for a, b in zip(words, words[1:])]


def _index(token):
    return int.from_bytes(hashlib.blake2b(token.encode(), digest_size=4).digest(), "big")


def document_vector(text):
    counts = Counter(map(_index, tokenize(text)))
    norm = K1 * (1 - B + B * sum(counts.values()) / AVERAGE_LENGTH)
    return {i: n * (K1 + 1) / (n + norm) for i, n in sorted(counts.items())}


def query_vector(text):
    return {i: 1.0 for i in sorted(set(map(_index, tokenize(text))))}
