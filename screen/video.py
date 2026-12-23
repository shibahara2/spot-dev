"""Shows a recording to Chrome state by state and makes an H.264 film of what it draws."""

import json
import os
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

from screen.chrome import Chrome
from screen.film import FPS, REPORT_S, cuts, frames, map_cut
from screen.server import Recording, serve

IMAGE = "spotdemo-video"
WORKERS = 3  # Chromes side by side


def sources(root: Path, map_run: str, run: str) -> list[Recording]:
    """The two recordings; only of runs that passed."""
    found = []
    for name in (map_run, run):
        result = Path(root) / f"{name}.json"
        if not result.exists() or not json.loads(result.read_text())["passed"]:
            raise SystemExit(f"{name}: 成功した実行ではないので、録画にしません")
        if not (Path(root) / f"{name}_screen/states.jsonl").exists():
            raise SystemExit(f"{name}: 画面の記録がありません（--screen --record で実行してください）")
        found.append(Recording(root, name))
    return found


def crate_after(root: Path, run: str) -> str | None:
    """The point after which a crate stood in the way; None when there was none."""
    boxes = json.loads((Path(root) / f"{run}.json").read_text())["metrics"].get("boxes")
    return "transformer_1" if boxes else None


def shown_states(states: list[dict]) -> list[dict]:
    """From the instruction to the report."""
    return [s for s in states if s.get("instruction") and not s.get("report")]


def share(work: list, workers: int) -> list[list]:
    ends = [round(len(work) * i / workers) for i in range(workers + 1)]
    return [work[a:b] for a, b in zip(ends, ends[1:], strict=False)]


def _ffmpeg(folder: Path, *arguments: str) -> list[str]:
    user = f"{os.getuid()}:{os.getgid()}"
    return ["docker", "run", "--rm", "-i", "--network=none", "--user", user, "-v", f"{folder}:/film", "-w", "/film", IMAGE,
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-y", *arguments]  # fmt: skip


def _draw(work: list[tuple[int, dict, dict]], ports: list[int], folder: Path, part: str) -> None:
    """Every picture of this part of the film, straight into ffmpeg."""
    pipe = ["-f", "image2pipe", "-framerate", str(FPS), "-c:v", "mjpeg", "-i", "-", "-an", "-c:v", "libx264",
            "-vf", "scale=in_range=full:out_range=tv,format=yuv420p", "-color_range", "tv", "-preset", "fast", "-crf", "20", part]  # fmt: skip
    encoder = subprocess.Popen(_ffmpeg(folder, *pipe), stdin=subprocess.PIPE)
    try:
        with Chrome() as chrome:
            opened, last, picture = None, None, b""
            for source, state, film in work:
                if source != opened:
                    chrome.open(f"http://127.0.0.1:{ports[source]}/?replay")
                    opened = source
                if (source, state, film) != last:
                    chrome.run(f"window.show({json.dumps(state)}, {json.dumps(film)})")
                    last, picture = (source, state, film), chrome.picture()
                encoder.stdin.write(picture)
        encoder.stdin.close()
        if encoder.wait(120):
            raise RuntimeError(f"ffmpeg ended with exit code {encoder.returncode}")
    finally:
        if encoder.poll() is None:
            encoder.terminate()


def make(root: Path, map_run: str, run: str, out: Path) -> float:
    """Write the film and return its length in seconds."""
    mapping, mission = sources(root, map_run, run)
    events = [json.loads(line) for line in (Path(root) / f"{run}_mission.jsonl").read_text().splitlines()]
    if not mission.states[-1].get("report"):
        raise SystemExit(f"{run}: 画面の記録に報告書がありません")
    work = [(0, mapping.states[i], film) for i, film in frames(mapping.states, [map_cut(mapping.states)])]
    walked = shown_states(mission.states)
    work += [(1, walked[i], film) for i, film in frames(walked, cuts(events, crate_after(root, run)))]
    report = {"caption": "", "speed": 1}
    turning = [min(max((k / FPS - 3) / (REPORT_S - 5), 0), 1) for k in range(REPORT_S * FPS)]  # 3 s still, 5 s down, 2 s still
    work += [(1, mission.states[-1], report | {"leaf": leaf}) for leaf in turning]
    servers = [serve(source, 0) for source in (mapping, mission)]
    errors: list[BaseException] = []

    def draw(*arguments) -> None:
        try:
            _draw(*arguments)
        except BaseException as error:  # noqa: BLE001 - told to the caller below
            errors.append(error)

    try:
        with tempfile.TemporaryDirectory(prefix="film-", dir=root) as folder:
            ports, parts = [s.server_port for s in servers], [f"{i}.mp4" for i in range(WORKERS)]
            threads = [threading.Thread(target=draw, args=(piece, ports, Path(folder), part))
                       for piece, part in zip(share(work, WORKERS), parts, strict=True)]  # fmt: skip
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()
            if errors:
                raise errors[0]
            (Path(folder) / "parts.txt").write_text("".join(f"file {part}\n" for part in parts))
            joined = ["-f", "concat", "-i", "parts.txt", "-c", "copy", "-movflags", "+faststart", "whole.mp4"]
            subprocess.run(_ffmpeg(Path(folder), *joined), check=True, stdin=subprocess.DEVNULL)
            Path(out).parent.mkdir(parents=True, exist_ok=True)
            (Path(folder) / "whole.mp4").replace(out)
    finally:
        for server in servers:
            server.shutdown()
            server.server_close()
    print(f"{out}: {len(work) / FPS:.0f} s", file=sys.stderr, flush=True)
    return len(work) / FPS
