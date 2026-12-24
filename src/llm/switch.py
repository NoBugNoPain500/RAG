"""LLM đổi được giữa local và api trong lúc chương trình đang chạy."""
from .client import LlmClient, load_llm_settings


class SwitchableLlm:
    """Nơi khác giữ một đối tượng này; đổi LLM bên trong không làm mất hội thoại.

    Không tự chuyển sang api khi local lỗi: việc đó gửi nội dung ra ngoài, phải do người dùng chọn.
    """

    def __init__(self, mode=None, model=None, load=load_llm_settings, make=LlmClient):
        self._load, self._make = load, make
        self._client = make(load(mode=mode, model=model))

    @property
    def settings(self):
        return self._client.settings

    def use(self, mode, model=None):
        """Đọc lại env nên sửa .env xong không cần khởi động lại. Cấu hình sai thì giữ LLM đang dùng."""
        client = self._make(self._load(mode=mode, model=model))
        self._client.close()
        self._client = client

    def describe(self):
        s = self.settings
        return f"{s.mode}, {s.model}, {s.base_url}"

    def complete_text(self, system, user):
        return self._client.complete_text(system, user)

    def complete_json(self, system, user, schema, quick=False):
        return self._client.complete_json(system, user, schema, quick)

    def close(self):
        self._client.close()
