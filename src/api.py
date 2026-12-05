"""Standard-library HTTP API for the member-services chatbot."""
from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
import sys
from urllib.parse import urlparse

sys.path.insert(0, str(Path(__file__).resolve().parent))

from engine import Chatbot  # noqa: E402

bot = Chatbot()


class Handler(BaseHTTPRequestHandler):
    def _json(self, status: int, body: dict) -> None:
        payload = json.dumps(body).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self) -> None:
        path = urlparse(self.path).path
        if path == "/health":
            self._json(200, {"status": "ok"})
            return
        if path.startswith("/sessions/"):
            session_id = path[len("/sessions/"):]
            session = bot.sessions.get(session_id)
            if session is None:
                self._json(404, {"error": "session not found"})
                return
            self._json(200, {
                "session": session.id,
                "turns": [
                    {"message": message, "intent": intent}
                    for message, intent in session.turns
                ],
            })
            return
        self._json(404, {"error": "not found"})

    def do_POST(self) -> None:
        path = urlparse(self.path).path
        if path != "/chat":
            self._json(404, {"error": "not found"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length))
            if not isinstance(payload, dict):
                raise ValueError("body must be an object")
        except (json.JSONDecodeError, UnicodeDecodeError, ValueError):
            self._json(400, {"error": "invalid JSON"})
            return

        message = payload.get("message")
        session_id = payload.get("session", "default")
        if not isinstance(message, str) or not message.strip():
            self._json(400, {"error": "message is required"})
            return
        if not isinstance(session_id, str) or not session_id:
            session_id = "default"

        self._json(200, bot.reply(session_id, message))

    def log_message(self, format: str, *args) -> None:
        return


def main() -> None:
    server = HTTPServer(("0.0.0.0", 8080), Handler)
    print("Member-services chatbot API listening on http://0.0.0.0:8080")
    server.serve_forever()


if __name__ == "__main__":
    main()
