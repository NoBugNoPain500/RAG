"""Đọc cấu hình embedding từ biến môi trường và file .env."""
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import dotenv_values

ENV_FILE = Path(__file__).resolve().parents[2] / ".env"
MODES = ("cpu", "cuda", "api")


class ConfigError(Exception):
    """Cấu hình trong env sai hoặc thiếu."""


@dataclass(frozen=True)
class EmbeddingSettings:
    mode: str
    model: str  # model của chế độ đang chọn
    batch_size: int
    query_prefix: str
    document_prefix: str
    api_base_url: str
    api_dimensions: int | None
    api_timeout: float
    api_key: str = field(default="", repr=False)  # không để lộ khi in ra log


def env_reader(env_file=ENV_FILE, environ=None):
    """Biến môi trường thật được ưu tiên hơn .env; giá trị rỗng coi như không đặt."""
    environ = os.environ if environ is None else environ
    file_values = dotenv_values(env_file) if env_file else {}

    def get(name, default=""):
        for source in (environ, file_values):
            value = source.get(name)
            if value and value.strip():
                return value
        return default

    return get


def load_settings(env_file=ENV_FILE, environ=None):
    get = env_reader(env_file, environ)
    mode = get("EMBEDDING_MODE", "cpu").strip().lower()
    if mode not in MODES:
        raise ConfigError(f"EMBEDDING_MODE={mode!r} không hợp lệ, chọn một trong: {', '.join(MODES)}")

    if mode == "api":
        model = get("EMBEDDING_API_MODEL", "text-embedding-3-small").strip()
    else:
        model = get("EMBEDDING_LOCAL_MODEL", "intfloat/multilingual-e5-small").strip()
    api_key = get("EMBEDDING_API_KEY").strip()
    if mode == "api" and not api_key:
        raise ConfigError("EMBEDDING_MODE=api cần có EMBEDDING_API_KEY")
    base_url = get("EMBEDDING_API_BASE_URL", "https://api.openai.com/v1").strip().rstrip("/")
    if mode == "api" and not re.match(r"https?://", base_url):
        raise ConfigError("EMBEDDING_API_BASE_URL phải bắt đầu bằng http:// hoặc https://")

    # Họ E5 được huấn luyện với tiền tố; thiếu tiền tố thì chất lượng tìm kiếm giảm.
    is_e5 = re.search(r"(^|[/_-])e5[_-]", model.lower()) is not None

    def prefix(name, e5_default):
        value = get(name)
        if value.strip().lower() == "none":
            return ""
        return value or (e5_default if is_e5 else "")

    dimensions = get("EMBEDDING_API_DIMENSIONS")
    return EmbeddingSettings(
        mode=mode, model=model,
        batch_size=_positive("EMBEDDING_BATCH_SIZE", get("EMBEDDING_BATCH_SIZE", "16"), int),
        query_prefix=prefix("EMBEDDING_QUERY_PREFIX", "query: "),
        document_prefix=prefix("EMBEDDING_DOCUMENT_PREFIX", "passage: "),
        api_base_url=base_url,
        api_dimensions=_positive("EMBEDDING_API_DIMENSIONS", dimensions, int) if dimensions else None,
        api_timeout=_positive("EMBEDDING_API_TIMEOUT", get("EMBEDDING_API_TIMEOUT", "60"), float),
        api_key=api_key,
    )


def _positive(name, value, kind):
    try:
        number = kind(value)
    except ValueError:
        number = 0
    if not 0 < number < float("inf"):
        raise ConfigError(f"{name}={value!r} phải là số lớn hơn 0")
    return number
