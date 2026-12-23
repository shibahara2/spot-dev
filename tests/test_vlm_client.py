import json
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from vlm.client import VlmClient, VlmDown, image_part

ANSWER = {
    "id": "x",
    "object": "chat.completion",
    "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "はい"}}],
    "usage": {"prompt_tokens": 12, "completion_tokens": 3, "total_tokens": 15},
}


class FakeServer:
    """An OpenAI-compatible server whose next reply the test decides."""

    def __init__(self):
        self.status, self.body, self.delay = 200, json.dumps(ANSWER).encode(), 0.0
        self.headers, self.request, self.promise = {}, None, None
        self.linger, self.drip, self.location = 0.0, 0.0, None
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):  # what a redirected POST becomes
                outer.headers = dict(self.headers)

            def do_POST(self):
                outer.headers = dict(self.headers)
                outer.path = self.path
                outer.request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                time.sleep(outer.delay)
                try:
                    self.send_response(outer.status)
                    if outer.promise:
                        self.send_header("Content-Length", str(outer.promise))
                    if outer.location:
                        self.send_header("Location", outer.location)
                    self.end_headers()
                    for i in range(len(outer.body) if outer.drip else 0):
                        self.wfile.write(outer.body[i : i + 1])
                        time.sleep(outer.drip)
                    if not outer.drip:
                        self.wfile.write(outer.body)
                    time.sleep(outer.linger)
                except OSError:
                    pass  # the client has given up

            def log_message(self, *_):
                pass

        self._http = HTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self._http.server_port}/v1"
        threading.Thread(target=self._http.serve_forever, daemon=True).start()

    def close(self):
        self._http.shutdown()
        self._http.server_close()


@pytest.fixture
def server():
    s = FakeServer()
    yield s
    s.close()


HELLO = [{"role": "user", "content": "こんにちは"}]


def test_a_reply_and_its_cost_are_recorded(server):
    calls = []
    client = VlmClient(server.url, "m", on_call=calls.append)
    message = client.chat([{"role": "user", "content": [image_part(b"png!")]}], "test", schema={"type": "object"})
    assert message["content"] == "はい"
    assert server.path == "/v1/chat/completions"
    assert server.request["model"] == "m" and server.request["temperature"] == 0
    assert server.request["messages"][0]["content"][0]["image_url"]["url"] == "data:image/png;base64,cG5nIQ=="
    assert server.request["response_format"]["json_schema"]["schema"] == {"type": "object"}
    (call,) = calls
    assert (call.purpose, call.prompt_tokens, call.completion_tokens, call.error) == ("test", 12, 3, None)
    assert call.sent_bytes == int(server.headers["Content-Length"]) and call.received_bytes == len(server.body)
    assert call.seconds > 0


@pytest.mark.parametrize("fault", ["refused", "silent", "http_500", "not_json", "no_choices", "null_message", "cut_short"])
def test_every_fault_is_vlm_down(server, fault):
    url, calls = server.url, []
    if fault == "refused":
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            url = f"http://127.0.0.1:{s.getsockname()[1]}/v1"
    elif fault == "silent":
        server.delay = 1.5
    elif fault == "http_500":
        server.status, server.body = 500, b"image input is not supported"
    elif fault == "not_json":
        server.body = b"<html>"
    elif fault == "null_message":
        server.body = b'{"choices": [{"message": null}]}'
    elif fault == "cut_short":
        server.promise = 1000
    else:
        server.body = b'{"choices": []}'
    start = time.monotonic()
    with pytest.raises(VlmDown) as error:
        VlmClient(url, "m", timeout_s=0.3, on_call=calls.append).chat(HELLO, "test")
    assert time.monotonic() - start < 1.0
    assert calls[0].error == str(error.value) != ""
    if fault == "http_500":
        assert "500" in str(error.value) and "image input is not supported" in str(error.value)


def test_the_key_is_sent_but_never_shown(server):
    server.status, server.body = 401, b'{"error": "wrong key s3cret"}'
    calls = []
    client = VlmClient(server.url, "m", key="s3cret", on_call=calls.append)
    with pytest.raises(VlmDown) as error:
        client.chat(HELLO, "test")
    assert server.headers["Authorization"] == "Bearer s3cret"
    assert "s3cret" not in str(error.value) and "s3cret" not in repr(client) + repr(calls)


def test_place(monkeypatch):
    assert VlmClient("http://localhost:8080/v1", "m").place == "同一PC"
    assert VlmClient("http://gpu.example.com:8080/v1", "m").place == "gpu.example.com"
    monkeypatch.setenv("VLM_URL", "http://localhost:9/v1")
    monkeypatch.setenv("VLM_PLACE", "GPUサーバー")
    assert VlmClient.from_env().place == "GPUサーバー"


def test_an_error_whose_text_never_comes_is_vlm_down(server):
    server.status, server.body, server.promise, server.linger = 500, b"", 100, 1.5
    calls = []
    with pytest.raises(VlmDown, match="HTTP 500"):
        VlmClient(server.url, "m", timeout_s=0.3, on_call=calls.append).chat(HELLO, "test")
    assert "500" in calls[0].error


def test_a_reply_that_only_trickles_in_is_given_up(server):
    server.drip = 0.1
    start = time.monotonic()
    with pytest.raises(VlmDown):
        VlmClient(server.url, "m", timeout_s=0.5).chat(HELLO, "test")
    assert time.monotonic() - start < 1.5


@pytest.mark.parametrize("status", [200, 401])
def test_no_part_of_the_key_is_left_where_the_text_is_cut(server, status):
    key = "k3y-" + "0123456789abcdef" * 3
    for before in range(120, 200, 7):
        server.status, server.body = status, b"x" * before + key.encode()
        with pytest.raises(VlmDown) as error:
            VlmClient(server.url, "m", key=key).chat(HELLO, "test")
        assert key[:8] not in str(error.value)


def test_the_key_does_not_follow_a_redirect(server):
    other = FakeServer()
    try:
        server.status, server.location = 302, other.url + "/chat/completions"
        with pytest.raises(VlmDown, match="302"):
            VlmClient(server.url, "m", key="s3cret").chat(HELLO, "test")
        assert other.headers == {}
    finally:
        other.close()
