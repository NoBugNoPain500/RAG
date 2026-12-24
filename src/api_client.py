"""Gọi API JSON có thử lại; dùng chung cho embedding và LLM."""
import logging
import time

import httpx

log = logging.getLogger(__name__)
RETRY_STATUS = {408, 409, 429, 500, 502, 503, 504}
FATAL_STATUS = {401, 403, 404}
MAX_ATTEMPTS = 5


class ApiError(Exception):
    """fatal=True: mọi lần gọi sau cũng sẽ lỗi (sai key, hết tiền, sai model)."""

    def __init__(self, message, fatal=False):
        super().__init__(message)
        self.fatal = fatal


class JsonApi:
    def __init__(self, base_url, api_key, timeout, transport=None, sleep=time.sleep):
        self.base_url, self.api_key, self._sleep = base_url, api_key, sleep
        self.client = httpx.Client(timeout=timeout, transport=transport,
                                   headers={"Authorization": f"Bearer {api_key}"} if api_key else {})

    def close(self):
        self.client.close()

    def post(self, path, payload, attempts=MAX_ATTEMPTS, timeout=None):
        url = f"{self.base_url}/{path}"
        extra = {"timeout": timeout} if timeout else {}
        for attempt in range(1, attempts + 1):
            delay = 2 ** (attempt - 1)
            try:
                response = self.client.post(url, json=payload, **extra)
            except httpx.TransportError as exc:
                problem = f"không kết nối được {url}: {type(exc).__name__}"
            else:
                if response.status_code == 200:
                    try:
                        return response.json()
                    except ValueError as exc:
                        raise ApiError(f"{url} trả về nội dung không phải JSON") from exc
                problem = f"API trả mã {response.status_code}: {' '.join(response.text.split())[:200]}"
                # Hết hạn mức cũng trả 429, nhưng chờ bao lâu cũng không hết.
                broke = "insufficient_quota" in response.text
                if broke or response.status_code not in RETRY_STATUS:
                    raise ApiError(self._hide_key(problem),
                                   broke or response.status_code in FATAL_STATUS)
                retry_after = response.headers.get("retry-after", "")
                if retry_after.isdigit():
                    delay = min(int(retry_after), 60)
            if attempt < attempts:
                log.warning("%s; thử lại sau %d giây", self._hide_key(problem), delay)
                self._sleep(delay)
        raise ApiError(self._hide_key(f"{problem} (đã thử {attempts} lần)"))

    def _hide_key(self, text):
        return text.replace(self.api_key, "***") if self.api_key else text
