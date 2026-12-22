"""Stage 0, last check: does the VLM keep answering while the simulator runs, and does memory suffice?

Run beside stage0/sensors.py. Standard library only; sends results/hand_rgb.png to an OpenAI-compatible server.
"""

import base64
import json
import os
import statistics
import sys
import threading
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from spotdemo.result import write_result

URL = os.environ.get("VLM_URL", "http://localhost:8080/v1")
MODEL = os.environ.get("VLM_MODEL", "qwen3.6-35b-a3b")
REQUESTS = 10
MIN_FREE_GB = 10.0
HEARTBEAT = Path("results/sensors_alive")  # stage0/sensors.py touches this while it runs


def simulator_alive() -> bool:
    return HEARTBEAT.exists() and time.time() - HEARTBEAT.stat().st_mtime < 5.0


def judge(answers: list[str], wanted: int, simulator_alive: bool, free_gb: float) -> bool:
    good = [a for a in answers if a and a.strip()]
    return len(good) == wanted and simulator_alive and free_gb >= MIN_FREE_GB


def available_gb() -> float:
    line = next(x for x in Path("/proc/meminfo").read_text().splitlines() if x.startswith("MemAvailable"))
    return int(line.split()[1]) / 1024**2


def ask(picture: str) -> tuple[float, str]:
    content = [
        {"type": "text", "text": "この画像に写っているものを1文で説明してください。"},
        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{picture}"}},
    ]
    body = {"model": MODEL, "messages": [{"role": "user", "content": content}], "max_tokens": 80}
    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {os.environ.get('VLM_API_KEY', 'none')}"}
    request = urllib.request.Request(f"{URL}/chat/completions", json.dumps(body).encode(), headers)
    start = time.monotonic()
    with urllib.request.urlopen(request, timeout=60) as reply:
        text = json.load(reply)["choices"][0]["message"]["content"]
    return time.monotonic() - start, text


def main() -> int:
    alive = simulator_alive()
    picture = base64.b64encode(Path("results/hand_rgb.png").read_bytes()).decode()
    lowest = [available_gb()]
    done = threading.Event()

    def watch() -> None:
        while not done.wait(1.0):
            lowest[0] = min(lowest[0], available_gb())

    threading.Thread(target=watch, daemon=True).start()
    seconds, answers, errors = [], [], []
    for _ in range(REQUESTS):
        try:
            took, text = ask(picture)
            seconds.append(took)
            answers.append(text)
        except OSError as error:
            errors.append(str(error))
    done.set()
    alive = alive and simulator_alive()
    passed = judge(answers, REQUESTS, alive, lowest[0])
    return write_result(
        "load",
        passed,
        {
            "answers": answers,
            "simulator_alive": alive,
            "median_s": statistics.median(seconds) if seconds else None,
            "slowest_s": max(seconds, default=None),
            "lowest_free_gb": lowest[0],
            "errors": errors,
        },
    )


if __name__ == "__main__":
    sys.exit(main())
