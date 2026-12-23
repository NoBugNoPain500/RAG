"""LLM chạy trên máy, có thể gồm nhiều server cùng model (ví dụ mỗi GPU một server)."""
import json
import threading

from api_client import ApiError, JsonApi

from .client import LlmClient, LlmSettings

PING = {"type": "object", "required": ["answer"], "additionalProperties": False,
        "properties": {"answer": {"type": "string"}}}


class LocalLlm(LlmClient):
    """Mỗi request tới server đang rảnh nhất."""

    def __init__(self, urls, model, parallel=2, timeout=600, context=16384, max_tokens=4096, extra=None,
                 transport=None, **options):
        super().__init__(LlmSettings(model, urls[0], parallel * len(urls), timeout, "schema", 0.0), transport)
        self.api.close()
        self.servers = [JsonApi(u.rstrip("/"), "", timeout, transport, **options) for u in urls]
        self.busy, self.lock = [0] * len(urls), threading.Lock()
        self.api = self  # LlmClient gọi self.api.post
        self.temperature, self.context, self.max_tokens, self.extra = 0.0, context, max_tokens, extra or {}

    def close(self):
        for s in self.servers:
            s.close()

    def complete_json(self, system, user, schema):
        # Server ép cấu trúc nhưng không cho model thấy schema; model nhỏ trả lời tốt hơn khi được thấy.
        system += "\n\nChỉ trả về một JSON theo đúng JSON Schema sau:\n" + json.dumps(schema, ensure_ascii=False)
        # Ollama lặng lẽ cắt nội dung quá dài. Ước lượng dư: tiếng Việt có hơn 2 ký tự mỗi token.
        if (len(system) + len(user)) // 2 + self.max_tokens > self.context:
            raise ApiError(f"nội dung {len(system) + len(user)} ký tự có thể vượt context {self.context} token")
        return super().complete_json(system, user, schema)

    def post(self, path, payload):
        with self.lock:
            i = self.busy.index(min(self.busy))
            self.busy[i] += 1
        try:
            return self.servers[i].post(path, {**payload, "temperature": self.temperature,
                                               "max_tokens": self.max_tokens, **self.extra})
        finally:
            with self.lock:
                self.busy[i] -= 1

    def check(self):
        """Hỏi thử từng server, để sai cấu hình thì biết ngay."""
        for s in self.servers:
            self.api = _Fixed(s, self)
            try:
                self.complete_json("Bạn là trợ lý.", "Thủ đô của Việt Nam là gì?", PING)
            finally:
                self.api = self


class _Fixed:
    def __init__(self, server, llm):
        self.server, self.llm = server, llm

    def post(self, path, payload):
        return self.server.post(path, {**payload, "max_tokens": self.llm.max_tokens, **self.llm.extra})
