import json
import sys
import threading
import unittest
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import api  # noqa: E402
from http.server import HTTPServer  # noqa: E402


class TestApi(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = HTTPServer(("127.0.0.1", 0), api.Handler)
        cls.port = cls.server.server_address[1]
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()

    def _req(self, method, path, payload=None, raw=None):
        url = f"http://127.0.0.1:{self.port}{path}"
        data = raw if raw is not None else (
            json.dumps(payload).encode() if payload is not None else None)
        req = urllib.request.Request(url, data=data, method=method,
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req) as resp:
                return resp.status, json.loads(resp.read())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read())

    def test_health(self):
        code, body = self._req("GET", "/health")
        self.assertEqual((code, body["status"]), (200, "ok"))

    def test_chat_roundtrip(self):
        code, body = self._req("POST", "/chat",
                               {"session": "api-1", "message": "Hello"})
        self.assertEqual(code, 200)
        self.assertEqual(body["intent"], "greeting")

    def test_missing_message_400(self):
        code, _ = self._req("POST", "/chat", {"session": "api-2"})
        self.assertEqual(code, 400)

    def test_invalid_json_400(self):
        code, _ = self._req("POST", "/chat", raw=b"{not json")
        self.assertEqual(code, 400)

    def test_unknown_path_404(self):
        code, _ = self._req("GET", "/nope")
        self.assertEqual(code, 404)


if __name__ == "__main__":
    unittest.main()
