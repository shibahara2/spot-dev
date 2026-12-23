"""Talk to a VLM behind an OpenAI-compatible API, and write down what every call cost. Standard library only."""

import base64
import http.client
import json
import os
import socket
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from urllib.parse import urlsplit

SAME_PC = "同一PC"


class VlmDown(Exception):
    """The server gave no usable answer."""


@dataclass(frozen=True)
class Call:
    purpose: str
    place: str
    model: str
    seconds: float
    sent_bytes: int
    received_bytes: int
    prompt_tokens: int | None
    completion_tokens: int | None
    error: str | None


def image_part(png: bytes) -> dict:
    return {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(png).decode()}}


def _is_this_pc(host: str) -> bool:
    """Whether a socket can be bound to the address, which only works for one's own."""
    try:
        for family, kind, _, _, address in socket.getaddrinfo(host, 0, type=socket.SOCK_STREAM):
            with socket.socket(family, kind) as s:
                s.bind(address)
                return True
    except OSError:
        pass
    return False


class _StayHere(urllib.request.HTTPRedirectHandler):
    """A redirect would carry the key to another address."""

    def redirect_request(self, *_):
        return None


_open = urllib.request.build_opener(_StayHere).open


def _read(reply, end: float) -> bytes:
    """The whole body, unless it takes longer than until end: a timeout of the socket starts anew with every byte."""
    parts = []
    while part := reply.read1(65536):
        parts.append(part)
        if time.monotonic() > end:
            raise TimeoutError("the reply took too long")
    if reply.length:
        raise http.client.IncompleteRead(b"", reply.length)
    return b"".join(parts)


def _reason(problem: urllib.error.HTTPError, end: float) -> str:
    try:
        return _read(problem, end).decode(errors="replace")
    except (OSError, http.client.HTTPException):
        return "(no text)"


class VlmClient:
    def __init__(self, url: str, model: str, key: str | None = None, place: str | None = None,
                 timeout_s: float = 60.0, on_call: Callable[[Call], None] | None = None) -> None:  # fmt: skip
        self._url, self.model, self._key = url.rstrip("/"), model, key
        host = urlsplit(url).hostname or url
        self.place = place or (SAME_PC if _is_this_pc(host) else host)
        self._timeout_s, self._on_call = timeout_s, on_call

    @classmethod
    def from_env(cls, on_call: Callable[[Call], None] | None = None) -> "VlmClient":
        """VLM_URL, VLM_MODEL, VLM_API_KEY; VLM_PLACE names the server on screen, needed behind a tunnel."""
        return cls(
            os.environ.get("VLM_URL") or "http://localhost:8080/v1",
            os.environ.get("VLM_MODEL") or "qwen3.6-35b-a3b",
            os.environ.get("VLM_API_KEY") or None,
            os.environ.get("VLM_PLACE") or None,
            on_call=on_call,
        )

    def __repr__(self) -> str:
        return f"VlmClient({self._url!r}, {self.model!r}, place={self.place!r})"

    def chat(self, messages: list, purpose: str, tools: list | None = None, schema: dict | None = None,
             max_tokens: int = 600) -> dict:  # fmt: skip
        """Return the assistant message; raise VlmDown when there is none."""
        body = {"model": self.model, "messages": messages, "temperature": 0, "max_tokens": max_tokens}
        if tools:
            body |= {"tools": tools}
        if schema:
            form = {"name": "answer", "strict": True, "schema": schema}
            body |= {"response_format": {"type": "json_schema", "json_schema": form}}
        headers = {"Content-Type": "application/json"} | ({"Authorization": f"Bearer {self._key}"} if self._key else {})
        data, raw, usage, error, message = json.dumps(body).encode(), b"", {}, None, None
        start = time.monotonic()
        try:
            request = urllib.request.Request(f"{self._url}/chat/completions", data, headers)
            with _open(request, timeout=self._timeout_s) as reply:
                raw = _read(reply, start + self._timeout_s)
            answer = json.loads(raw)
            message, usage = answer["choices"][0]["message"], answer.get("usage") or {}
            message["role"]  # it may be null
        except urllib.error.HTTPError as problem:
            error = f"HTTP {problem.code}: {_reason(problem, start + self._timeout_s)}"
        except (OSError, http.client.HTTPException) as problem:
            error = f"no answer: {problem}"
        except (ValueError, LookupError, TypeError, AttributeError):
            error = f"not a chat completion: {raw.decode(errors='replace')}"
        if error and self._key:
            error = error.replace(self._key, "***")
        error = error and error[:200]  # only now: a key cut in two would not be found
        if self._on_call:
            self._on_call(Call(purpose, self.place, self.model, time.monotonic() - start, len(data), len(raw),
                               usage.get("prompt_tokens"), usage.get("completion_tokens"), error))  # fmt: skip
        if error:
            raise VlmDown(error)
        return message
