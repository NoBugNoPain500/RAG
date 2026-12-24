"""Gọi LLM và nhận JSON đúng cấu trúc. Cấu hình bằng các biến LLM_* trong env."""
import json
import re
from dataclasses import dataclass, field

from api_client import ApiError, JsonApi
from embedding.config import ENV_FILE, ConfigError, env_reader


@dataclass(frozen=True)
class LlmSettings:
    model: str
    base_url: str
    concurrency: int
    timeout: float
    json_mode: str
    temperature: float | None
    api_key: str = field(default="", repr=False)
    mode: str = "api"


def load_llm_settings(env_file=ENV_FILE, environ=None, need_key=True, mode=None, model=None):
    """mode, model: ghi đè LLM_MODE và tên model trong env, dùng khi đổi LLM lúc đang chạy."""
    get = env_reader(env_file, environ)
    where = (mode or get("LLM_MODE", "api")).strip().lower()
    if where == "api":
        key = get("LLM_API_KEY").strip()
        if need_key and not key:
            raise ConfigError("LLM_MODE=api cần có LLM_API_KEY")
        url_name, base = "LLM_BASE_URL", get("LLM_BASE_URL", "https://api.openai.com/v1")
        model = model or get("LLM_MODEL", "gpt-5.4-mini").strip()
    elif where == "local":
        key = ""  # không bao giờ gửi key của dịch vụ ngoài tới máy chủ local
        url_name, base = "LLM_LOCAL_BASE_URL", get("LLM_LOCAL_BASE_URL", "http://localhost:11434/v1")
        model = model or get("LLM_LOCAL_MODEL").strip()
        if not model:
            raise ConfigError("LLM_MODE=local cần có LLM_LOCAL_MODEL")
    else:
        raise ConfigError(f"LLM_MODE={where!r} không hợp lệ, chọn api hoặc local")
    base = base.strip().rstrip("/")
    if not re.match(r"https?://", base):
        raise ConfigError(f"{url_name} phải bắt đầu bằng http:// hoặc https://")
    json_mode = get("LLM_JSON_MODE", "schema").strip().lower()
    if json_mode not in ("schema", "object", "none"):
        raise ConfigError(f"LLM_JSON_MODE={json_mode!r} không hợp lệ, chọn schema, object hoặc none")
    try:
        concurrency = int(get("LLM_CONCURRENCY", "4"))
        timeout = float(get("LLM_TIMEOUT", "120"))
        raw = get("LLM_TEMPERATURE")
        temperature = float(raw) if raw else None
    except ValueError as exc:
        raise ConfigError(f"LLM_CONCURRENCY, LLM_TIMEOUT, LLM_TEMPERATURE phải là số: {exc}") from exc
    if concurrency < 1 or not timeout > 0:
        raise ConfigError("LLM_CONCURRENCY và LLM_TIMEOUT phải lớn hơn 0")
    return LlmSettings(model, base, concurrency, timeout,
                       json_mode, temperature, key, where)


QUICK_TIMEOUT = 25  # giây


class LlmClient:
    def __init__(self, settings, transport=None, **options):
        self.settings, self.model = settings, settings.model
        self.api = JsonApi(settings.base_url, settings.api_key, settings.timeout, transport, **options)

    def close(self):
        self.api.close()

    def complete_text(self, system, user):
        """Trả về câu trả lời dạng văn bản."""
        payload = {"model": self.model, "messages": [{"role": "system", "content": system},
                                                     {"role": "user", "content": user}]}
        if self.settings.temperature is not None:
            payload["temperature"] = self.settings.temperature
        content = self._content(self.api.post("chat/completions", payload))
        # Một số model local viết phần suy nghĩ lẫn vào câu trả lời.
        text = re.sub(r"<think>.*?</think>", "", content, flags=re.S).strip()
        if not text:
            raise ApiError("LLM không trả lời: nội dung rỗng")
        return text

    def complete_json(self, system, user, schema, quick=False):
        """Trả về dict. JSON hỏng thì hỏi lại đúng một lần, kèm lý do.

        quick: cho bước phụ có cách thay thế, bỏ cuộc sớm thay vì bắt người dùng chờ.
        """
        options = {}
        if quick:
            options["attempts"] = 2
            if self.settings.mode == "api":  # LLM trên máy vốn chậm, không ép thời gian
                options["timeout"] = min(self.settings.timeout, QUICK_TIMEOUT)
        mode = self.settings.json_mode
        if mode != "schema":
            system += "\n\nChỉ trả về một JSON theo đúng JSON Schema sau:\n" + json.dumps(
                schema, ensure_ascii=False)
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        payload = {"model": self.model, "messages": messages}
        if self.settings.temperature is not None:
            payload["temperature"] = self.settings.temperature
        if mode == "schema":
            payload["response_format"] = {"type": "json_schema", "json_schema": {
                "name": "result", "strict": True, "schema": schema}}
        elif mode == "object":
            payload["response_format"] = {"type": "json_object"}

        for attempt in range(2):
            content = self._content(self.api.post("chat/completions", payload, **options))
            try:
                data = json.loads(re.sub(r"^\s*```(?:json)?|```\s*$", "", content))
                if not isinstance(data, dict):
                    raise ValueError("không phải object")
                missing = [k for k in schema["required"] if not isinstance(data.get(k), (list, str))]
                if missing:
                    raise ValueError(f"thiếu trường {missing}")
                return data
            except ValueError as exc:
                if attempt:
                    raise ApiError(f"LLM trả về JSON không hợp lệ hai lần: {exc}") from exc
                payload["messages"] = messages + [
                    {"role": "assistant", "content": content},
                    {"role": "user", "content": f"JSON không hợp lệ ({exc}). Trả lại toàn bộ JSON đúng."}]

    @staticmethod
    def _content(body):
        try:
            choice = body["choices"][0]
            message = choice["message"]
        except (KeyError, IndexError, TypeError) as exc:
            raise ApiError("LLM trả về dữ liệu không đúng dạng /chat/completions") from exc
        if choice.get("finish_reason") == "length":
            raise ApiError("câu trả lời của LLM bị cắt vì quá dài")
        if message.get("refusal") or not message.get("content"):
            raise ApiError(f"LLM không trả lời: {message.get('refusal') or 'nội dung rỗng'}")
        return message["content"]
