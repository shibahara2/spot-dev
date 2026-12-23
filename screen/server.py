"""Hands the state of the demo to the browser on this computer. Standard library and pictures only, no ROS.

The page draws what /state says and nothing else, so a recording of the states is a recording of the screen.
"""

import io
import json
import re
import shutil
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import numpy as np
from PIL import Image

from screen.story import Story

PAGE = Path(__file__).with_name("page.html")
IMAGES = ("view", "hand", "map")
KINDS = {b"\xff\xd8": "image/jpeg", b"\x89P": "image/png"}
UNKNOWN, FREE, WALL = (17, 22, 30), (46, 56, 71), (205, 214, 226)
AROUND = 10  # cells of the map to show around the known ones


def map_picture(cells: np.ndarray, resolution: float, origin: tuple[float, float]) -> tuple[bytes, tuple, tuple]:
    """A PNG of the known part of an occupancy grid, where its lower left corner is, and its size, in metres."""
    known = cells >= 0
    if not known.any():
        known[:] = True
    rows, columns = np.flatnonzero(known.any(1)), np.flatnonzero(known.any(0))
    top, right = min(rows[-1] + AROUND + 1, cells.shape[0]), min(columns[-1] + AROUND + 1, cells.shape[1])
    bottom, left = max(rows[0] - AROUND, 0), max(columns[0] - AROUND, 0)
    part = cells[bottom:top, left:right]
    colours = np.empty((*part.shape, 3), np.uint8)
    colours[:] = FREE
    colours[part < 0], colours[part >= 50] = UNKNOWN, WALL
    out = io.BytesIO()
    Image.fromarray(colours[::-1]).save(out, "PNG")
    corner = (float(origin[0] + left * resolution), float(origin[1] + bottom * resolution))
    return out.getvalue(), corner, (part.shape[1] * resolution, part.shape[0] * resolution)


def _event(line: bytes) -> dict | None:
    """None for a line that was cut off when its writer was killed."""
    try:
        event = json.loads(line)
    except ValueError:
        return None
    return event if isinstance(event, dict) else None


class Diary:
    """Reads the finished lines of a file that is being written. replaced is True after poll() began a new file."""

    def __init__(self, path: Path) -> None:
        self._path, self._file, self._read, self.replaced = Path(path), None, 0, False

    def poll(self) -> list[dict]:
        self.replaced = False
        try:
            now = self._path.stat()
        except FileNotFoundError:
            self.replaced, self._file, self._read = self._file is not None, None, 0
            return []
        if self._file != now.st_ino or now.st_size < self._read:
            self.replaced, self._file, self._read = self._file is not None, now.st_ino, 0
        with open(self._path, "rb") as f:
            f.seek(self._read)
            whole = f.read()
        whole = whole[: whole.rfind(b"\n") + 1]
        self._read += len(whole)
        return list(filter(None, map(_event, whole.splitlines())))


class Board:
    """What is on the screen now. Its methods may be called from several threads."""

    def __init__(self, results: Path, name: str, record: bool = False) -> None:
        self._report = Path(results) / f"{name}_report.html"
        self._diary, self._story = Diary(Path(results) / f"{name}_mission.jsonl"), Story()
        self._lock, self._more = threading.RLock(), {}
        self._images: dict[str, tuple[int, bytes]] = {}
        self._folder, self._states = Path(results) / f"{name}_screen", None
        self._saved: dict[str, int] = {}
        self._last: dict | None = None
        if record:
            shutil.rmtree(self._folder, ignore_errors=True)
            for kind in IMAGES:
                (self._folder / kind).mkdir(parents=True)
            self._states = open(self._folder / "states.jsonl", "w", buffering=1)  # noqa: SIM115 - open until close()

    def refresh(self) -> None:
        """Take in what is new in the diary."""
        with self._lock:
            events = self._diary.poll()
            if self._diary.replaced:
                self._story = Story()
            for event in events:
                self._story.feed(event)

    def update(self, **more) -> None:
        with self._lock:
            self._more |= more

    def put_image(self, kind: str, data: bytes) -> None:
        with self._lock:
            self._images[kind] = (self._images.get(kind, (0, b""))[0] + 1, data)

    def put_map(self, picture: bytes, place: dict) -> None:
        """A new map belongs to another floor: the names on it are gone until that floor's are given."""
        with self._lock:
            before = self._images.get("map", (0, b""))[1]
            if before and before != picture:
                self._more["points"] = []
            self.put_image("map", picture)
            self._more["map"] = place

    def drop_image(self, kind: str) -> None:
        """Show none of this kind. Its numbers go on, so that nothing old is taken for new."""
        with self._lock:
            if kind in self._images:
                self._images[kind] = (self._images[kind][0], b"")

    def state(self) -> dict:
        with self._lock:
            story = self._story.state()
            images = {k: n for k, (n, data) in self._images.items() if data}
            return story | self._more | {"images": images, "report": bool(story["ended"]) and self._report.exists()}

    def image(self, kind: str, _number: int | None = None) -> bytes | None:
        with self._lock:
            return self._images.get(kind, (0, b""))[1] or None

    def report(self) -> bytes | None:
        return self._report.read_bytes() if self._report.exists() else None

    def record(self) -> None:
        """Keep the present state, and those pictures of it that are new."""
        if self._states is None:
            return
        with self._lock:
            state, images = self.state(), dict(self._images)
        for kind, (number, data) in images.items():
            if data and self._saved.get(kind) != number:
                (self._folder / kind / str(number)).write_bytes(data)
                self._saved[kind] = number
        if state != self._last:
            self._states.write(json.dumps(state, ensure_ascii=False) + "\n")
            self._last = state

    def close(self) -> None:
        if self._states:
            self.refresh()
            self.record()  # the end of the mission: no picture comes after it
            self._states.close()


class Recording:
    """A recorded screen, to be shown again state by state."""

    def __init__(self, results: Path, name: str) -> None:
        self._folder, self._report = Path(results) / f"{name}_screen", Path(results) / f"{name}_report.html"
        states = [json.loads(line) for line in (self._folder / "states.jsonl").read_text().splitlines()]
        states = [s for s in states if s.get("t") is not None]
        again = [i for i in range(1, len(states)) if states[i]["t"] < states[i - 1]["t"]]
        self.states = states[again[-1] :] if again else states  # the simulator may have needed several starts

    def state(self) -> dict:
        return self.states[0]

    def image(self, kind: str, number: int | None = None) -> bytes | None:
        path = self._folder / kind / str(number)
        return path.read_bytes() if path.is_file() else None

    def report(self) -> bytes | None:
        return self._report.read_bytes() if self._report.exists() else None


def serve(source, port: int) -> ThreadingHTTPServer:
    """Serve a Board or a Recording to this computer only, in the background."""

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_GET(self) -> None:  # noqa: N802 - the library's name
            path, query = urlsplit(self.path).path, parse_qs(urlsplit(self.path).query)
            body = kind = None
            image = re.fullmatch(r"/image/(\w+)", path)
            if path == "/":
                body, kind = PAGE.read_bytes(), "text/html; charset=utf-8"
            elif path == "/state":
                body, kind = json.dumps(source.state(), ensure_ascii=False).encode(), "application/json"
            elif path == "/report":
                body, kind = source.report(), "text/html; charset=utf-8"
            elif image and image[1] in IMAGES:
                number = query.get("n", [""])[0]
                body = source.image(image[1], int(number) if number.isdecimal() else None)
                kind = KINDS.get((body or b"")[:2], "application/octet-stream")
            if body is None:
                body, kind = b"", None
            self.send_response(200 if kind else 404)
            if kind:
                self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass  # the browser has gone

        def log_message(self, *_) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server
