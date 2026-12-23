"""Chạy từ thư mục gốc dự án: python -m unittest discover tests"""
import json
import logging
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import httpx
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from embedding.config import ConfigError, load_settings  # noqa: E402
from embedding.embedder import ApiEmbedder, EmbeddingError, LocalEmbedder  # noqa: E402

API = {"EMBEDDING_MODE": "api", "EMBEDDING_API_KEY": "sk-bi-mat", "EMBEDDING_BATCH_SIZE": "2"}


def settings(**env):
    return load_settings(env_file=None, environ=env)


class Config(unittest.TestCase):
    def test_switching_mode_selects_model(self):
        env = {"EMBEDDING_LOCAL_MODEL": "a/local", "EMBEDDING_API_MODEL": "remote", "EMBEDDING_API_KEY": "k"}
        for mode, model in (("cpu", "a/local"), ("CUDA", "a/local"), ("api", "remote")):
            s = settings(EMBEDDING_MODE=mode, **env)
            self.assertEqual((s.mode, s.model), (mode.lower(), model))

    def test_environment_overrides_env_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp, ".env")
            f.write_text("EMBEDDING_MODE=cuda\nEMBEDDING_BATCH_SIZE=4\n")
            self.assertEqual(load_settings(f, {}).mode, "cuda")
            s = load_settings(f, {"EMBEDDING_MODE": "cpu", "EMBEDDING_BATCH_SIZE": ""})
            self.assertEqual((s.mode, s.batch_size), ("cpu", 4))

    def test_invalid_values_name_the_variable(self):
        cases = [({"EMBEDDING_MODE": "gpu"}, "EMBEDDING_MODE"),
                 ({"EMBEDDING_MODE": "api"}, "EMBEDDING_API_KEY"),
                 ({"EMBEDDING_BATCH_SIZE": "0"}, "EMBEDDING_BATCH_SIZE"),
                 ({"EMBEDDING_API_TIMEOUT": "nan"}, "EMBEDDING_API_TIMEOUT"),
                 ({**API, "EMBEDDING_API_BASE_URL": "abc"}, "EMBEDDING_API_BASE_URL")]
        for env, name in cases:
            with self.subTest(env), self.assertRaisesRegex(ConfigError, name):
                settings(**env)

    def test_prefixes(self):
        self.assertEqual(settings().document_prefix, "passage: ")
        self.assertEqual(settings(EMBEDDING_QUERY_PREFIX="none").query_prefix, "")
        self.assertEqual(settings(EMBEDDING_LOCAL_MODEL="BAAI/bge-m3").document_prefix, "")

    def test_key_not_in_repr(self):
        self.assertNotIn("sk-bi-mat", repr(settings(**API)))


class Api(unittest.TestCase):
    def setUp(self):
        logging.disable(logging.WARNING)
        self.addCleanup(logging.disable, logging.NOTSET)

    def embedder(self, handler, **env):
        self.sleeps = []
        return ApiEmbedder(settings(**{**API, **env}), httpx.MockTransport(handler),
                           sleep=self.sleeps.append)

    def test_batches_keep_order_and_vectors_are_normalized(self):
        requests = []

        def handler(request):
            body = json.loads(request.content)
            requests.append((str(request.url), request.headers["authorization"], body))
            data = [{"index": i, "embedding": [float(t), 1.0]} for i, t in enumerate(body["input"])]
            return httpx.Response(200, json={"data": data[::-1]})

        out = self.embedder(handler, EMBEDDING_API_DIMENSIONS="2").embed_documents(["1", "2", "3"])
        np.testing.assert_allclose(out[:, 0] / out[:, 1], [1, 2, 3], rtol=1e-5)
        np.testing.assert_allclose(np.linalg.norm(out, axis=1), 1, rtol=1e-5)
        self.assertEqual([r[2]["input"] for r in requests], [["1", "2"], ["3"]])
        self.assertEqual(requests[0][:2], ("https://api.openai.com/v1/embeddings", "Bearer sk-bi-mat"))
        self.assertEqual(requests[0][2]["dimensions"], 2)

    def test_retries_rate_limit_then_succeeds(self):
        replies = [httpx.Response(429, headers={"retry-after": "7"}), httpx.Response(503),
                   httpx.Response(200, json={"data": [{"index": 0, "embedding": [1, 0]}]})]
        out = self.embedder(lambda r: replies.pop(0)).embed_query("x")
        self.assertEqual(out.tolist(), [1, 0])
        self.assertEqual(self.sleeps, [7, 2])

    def test_bad_key_fails_at_once_without_leaking_it(self):
        e = self.embedder(lambda r: httpx.Response(401, text="Incorrect API key: sk-bi-mat"))
        with self.assertRaises(EmbeddingError) as caught:
            e.embed_query("x")
        self.assertIn("401", str(caught.exception))
        self.assertNotIn("sk-bi-mat", str(caught.exception))
        self.assertEqual(self.sleeps, [])

    def test_missing_vector_is_error(self):
        e = self.embedder(lambda r: httpx.Response(200, json={"data": [{"index": 0, "embedding": [1]}]}))
        with self.assertRaisesRegex(EmbeddingError, "1 vector cho 2"):
            e.embed_documents(["a", "b"])


class Local(unittest.TestCase):
    def setUp(self):
        try:
            import torch  # noqa: F401
            import sentence_transformers  # noqa: F401
        except ImportError:
            self.skipTest("chưa cài sentence-transformers")

    def test_cuda_missing_is_clear_error(self):
        with mock.patch("torch.cuda.is_available", return_value=False):
            with self.assertRaisesRegex(ConfigError, "EMBEDDING_MODE=cpu"):
                LocalEmbedder(settings(EMBEDDING_MODE="cuda"))

    def test_mode_is_passed_as_device(self):
        for mode in ("cpu", "cuda"):
            with mock.patch("torch.cuda.is_available", return_value=True), \
                    mock.patch("sentence_transformers.SentenceTransformer") as model:
                LocalEmbedder(settings(EMBEDDING_MODE=mode))
                self.assertEqual(model.call_args.kwargs["device"], mode)


if __name__ == "__main__":
    unittest.main()
