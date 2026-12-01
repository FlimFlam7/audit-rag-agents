"""Tests for the Open WebUI backend (requests is mocked; no server needed)."""
import sys
import unittest
from pathlib import Path
from unittest import mock

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from inference import llm_client as L


def resp(code=200, content="hi", text=""):
    r = mock.Mock(status_code=code, text=text)
    r.json.return_value = {"choices": [{"message": {"content": content}}]}
    return r


class OpenWebUI(unittest.TestCase):
    def setUp(self):
        self.c = L.OpenWebUIClient("http://host:8080/", "sk-test", "my-model")
        p = mock.patch.object(L, "_sleep", lambda s: None)
        p.start()
        self.addCleanup(p.stop)

    def test_request_shape_and_auth(self):
        with mock.patch.object(L.requests, "post", return_value=resp(content="pong")) as post:
            out = self.c.generate("p", system="sys", json_mode=True)
        self.assertEqual(out, "pong")
        args, kw = post.call_args
        self.assertEqual(args[0], "http://host:8080/api/chat/completions")
        self.assertEqual(kw["headers"]["Authorization"], "Bearer sk-test")
        self.assertEqual(kw["json"]["messages"][0], {"role": "system", "content": "sys"})
        self.assertEqual(kw["json"]["response_format"], {"type": "json_object"})

    def test_strips_json_fence_only_in_json_mode(self):
        fenced = '```json\n{"a": 1}\n```'
        with mock.patch.object(L.requests, "post", return_value=resp(content=fenced)):
            self.assertEqual(self.c.generate("p", json_mode=True), '{"a": 1}')
            self.assertEqual(self.c.generate("p", json_mode=False), fenced)

    def test_retries_5xx_then_succeeds(self):
        with mock.patch.object(L.requests, "post", side_effect=[resp(503, text="busy"), resp(content="ok")]) as post:
            self.assertEqual(self.c.generate("p"), "ok")
        self.assertEqual(post.call_count, 2)

    def test_bad_key_is_permanent(self):
        with mock.patch.object(L.requests, "post", return_value=resp(401)) as post:
            with self.assertRaisesRegex(RuntimeError, "rejected the API key"):
                self.c.generate("p")
        self.assertEqual(post.call_count, 1)

    def test_unreachable_raises_after_retries(self):
        with mock.patch.object(L.requests, "post", side_effect=requests.exceptions.ConnectionError()) as post:
            with self.assertRaisesRegex(RuntimeError, "Could not reach Open WebUI"):
                self.c.generate("p")
        self.assertEqual(post.call_count, L.LLM_MAX_RETRIES + 1)

    def test_response_format_rejected_falls_back_without_it(self):
        with mock.patch.object(L.requests, "post", side_effect=[resp(400, text="bad"), resp(content="{}")]) as post:
            self.assertEqual(self.c.generate("p", json_mode=True), "{}")
        self.assertNotIn("response_format", post.call_args_list[1].kwargs["json"])

    def test_malformed_response_shape(self):
        bad = mock.Mock(status_code=200)
        bad.json.return_value = {"nope": 1}
        with mock.patch.object(L.requests, "post", return_value=bad):
            with self.assertRaisesRegex(RuntimeError, "unexpected response shape"):
                self.c.generate("p")

    def test_unconfigured(self):
        with self.assertRaisesRegex(RuntimeError, "not configured"):
            L.OpenWebUIClient("", "", "").generate("p")

    def test_factory_selects_backend(self):
        with mock.patch.object(L, "LLM_BACKEND", "openwebui"), \
             mock.patch.object(L, "OPENWEBUI_URL", "http://h:1"), \
             mock.patch.object(L, "OPENWEBUI_API_KEY", "k"), \
             mock.patch.object(L, "OPENWEBUI_MODEL", "m1"), \
             mock.patch.object(L, "OPENWEBUI_VERIFIER_MODEL", "m2"):
            self.assertIsInstance(L.remote_client(), L.OpenWebUIClient)
            self.assertEqual(L.remote_client().model, "m1")
            self.assertEqual(L.verifier_client().model, "m2")
        self.assertIsInstance(L.remote_client(), L.OllamaClient)


if __name__ == "__main__":
    unittest.main()
