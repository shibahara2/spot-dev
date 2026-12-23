"""The whole demo with one command.

  python stage4/run.py check                 is everything there that the demo needs?
  python stage4/run.py demo                  the demo with its screen; Ctrl+C ends it and cleans up
  python stage4/run.py demo --floors 1       the short one, without the elevator
  python stage4/run.py series --seeds 321 322 323 324 325    five in a row (R12)
  python stage4/run.py video --map-run M --run R             a film of two recorded runs
"""

import argparse
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import NamedTuple

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from screen import video
from screen.chrome import browser
from spotdemo.result import write_result
from stage1.run import Session, exit_cleanly_when_terminated, held_signals, start_screen
from stage2 import run as stage2
from vlm import check as vlm_check
from vlm.client import VlmClient

RESULTS = REPO / "results"
MEMORY_GB, DISK_GB = 40, 5
SAY = "1階と2階の計器を確認して、異常があれば報告して"
CRATE = ["aisle", "6.5", "2.5", "0.8", "0.8", "0.8", "transformer_1"]  # put in the way once the robot has passed
CLEANING_S = 90  # a run stops five containers and the simulator


class Needs(NamedTuple):
    isaac: bool
    ros_image: bool
    chrome: str | None
    display: bool
    port_free: bool
    memory_gb: float
    disk_gb: float
    vlm: str | None  # what vlm.check says


def port_free(port: int) -> bool:
    try:
        socket.create_server(("127.0.0.1", port)).close()
    except OSError:
        return False
    return True


def look(port: int) -> Needs:
    memory = dict(line.split(":") for line in Path("/proc/meminfo").read_text().splitlines())
    image = subprocess.run(["docker", "image", "inspect", "spotdemo-ros"], capture_output=True, check=False)
    return Needs(
        isaac=any(REPO.glob(".venv/lib/python3*/site-packages/isaacsim")),
        ros_image=image.returncode == 0,
        chrome=browser(),
        display=bool(os.environ.get("DISPLAY")),
        port_free=port_free(port),
        memory_gb=int(memory["MemAvailable"].split()[0]) / 1024**2,
        disk_gb=shutil.disk_usage(REPO).free / 1024**3,
        vlm=vlm_check.check(VlmClient.from_env()),
    )


def problems(needs: Needs, browser: bool = True, port: int = 8765) -> list[str]:
    """One line for each thing that would stop the demo."""
    vlm = {
        "no_vision": "VLMサーバーが画像を扱えません（画像に対応したモデルで起動してください）",
        "no_tools": "VLMサーバーがtoolを使えません（toolに対応した設定で起動してください）",
    }.get(needs.vlm, "VLMサーバーが応答しません（VLM_URLと、サーバーの起動を確かめてください）")
    checks = [
        (needs.isaac, "Isaac Simの環境がありません（uv sync --group sim --group dev）"),
        (needs.ros_image, "ROSのイメージspotdemo-rosがありません（docker build -t spotdemo-ros - < docker/Dockerfile.ros）"),
        (needs.chrome or not browser, "Chromeが見つかりません"),
        (needs.display or not browser, "画面につながっていません（デスクトップの端末から実行してください）"),
        (needs.port_free, f"ポート{port}が使われています（前のデモが残っていないか確かめてください）"),
        (needs.memory_gb >= MEMORY_GB, f"空きメモリが足りません（{needs.memory_gb:.0f} GB、必要は{MEMORY_GB} GB）"),
        (needs.disk_gb >= DISK_GB, f"空きディスクが足りません（{needs.disk_gb:.0f} GB、必要は{DISK_GB} GB）"),
        (needs.vlm is None, vlm),
    ]
    return [line for good, line in checks if not good]


def check(args) -> int:
    print("始める前の確認をしています", flush=True)
    found = problems(look(args.port), args.browser, args.port)
    for line in found:
        print(f"NG  {line}", flush=True)
    if not found:
        print("OK  始められます", flush=True)
    return 1 if found else 0


def mission_arguments(args) -> argparse.Namespace:
    """The demo as stage2/run.py knows it."""
    both = len(args.floors) > 1
    words = ["mission", "--name", args.name, "--seed", str(args.seed), "--domain", str(args.domain), "--view",
             "--floors", *map(str, args.floors), "--hot", "switchgear_2=92" if both else "transformer_2=92",
             "--box", *CRATE, "--timeout", "3600"]  # fmt: skip
    if args.say or both:
        words += ["--say", args.say or SAY]
    return stage2.arguments(words)


def open_browser(session: Session, url: str, profile: str) -> subprocess.Popen | None:
    """Full screen, in a Chrome of its own. None when the page does not come up; the demo does not need it."""
    end = time.monotonic() + 30
    while time.monotonic() < end:
        try:
            urllib.request.urlopen(f"{url}/state", timeout=2).close()
        except OSError:
            time.sleep(0.3)
            continue
        flags = [f"--user-data-dir={profile}", "--no-first-run", "--no-default-browser-check", "--password-store=basic"]
        return session.start("browser", [browser(), *flags, "--kiosk", url], vital=False)
    print("画面を開けませんでした。デモはこのまま続けます", flush=True)
    return None


def wait_for_ctrl_c() -> None:
    while True:
        time.sleep(1)


def demo(args) -> int:
    if check(args):
        return 1
    url, mission = f"http://127.0.0.1:{args.port}", mission_arguments(args)
    stage2.discard_results(args.name)  # before the screen opens, or it would show the run before
    with (
        tempfile.TemporaryDirectory(prefix="spotdemo-chrome-", ignore_cleanup_errors=True) as profile,
        Session(f"{args.name}_show", args.domain) as show,
    ):
        start_screen(show, args.name, args.port, args.record)
        window = open_browser(show, url, profile) if args.browser else None
        print(f"画面: {url}（閉じてしまったら、ブラウザーでこの住所を開けば続きが出ます）", flush=True)
        code = stage2.execute(mission)
        if args.browser:
            shown = "報告書を表示しています" if (RESULTS / f"{args.name}_report.html").exists() else "報告書はありません"
            closed = f"。窓は閉じられています: {url}" if window is None or window.poll() is not None else ""
            print(f"終わりました。{shown}{closed}。この端末でCtrl+Cを押すと片付けます", flush=True)
            wait_for_ctrl_c()
    return code


def run_to_the_end(argv: list[str]) -> int:
    """Its exit code. When we are told to stop, it is given the time to clean up."""
    process = None
    try:
        with held_signals():
            process = subprocess.Popen(argv, cwd=REPO, start_new_session=True)
        return process.wait()
    finally:
        if process and process.poll() is None:
            process.send_signal(signal.SIGTERM)
            process.wait(CLEANING_S)


def run_series(seeds: list[int], one: Callable[[str, int], None], root: Path = RESULTS) -> int:
    """Every seed once, one after another. Four of five must pass; a run that breaks has failed."""
    runs, name = [], f"series_{seeds[0]}"
    for seed in seeds:
        result = Path(root) / f"{name}_{seed}.json"
        result.unlink(missing_ok=True)
        begun = time.monotonic()
        one(result.stem, seed)
        told = json.loads(result.read_text()) if result.exists() else {"passed": False, "metrics": {"error": "no result"}}
        more = {k: told["metrics"].get(k) for k in ("ended", "error", "starts", "simulated_s", "realtime_factor")}
        runs.append({"seed": seed, "passed": told["passed"], "real_s": time.monotonic() - begun} | more)
    return write_result(name, 5 * sum(r["passed"] for r in runs) >= 4 * len(runs), {"runs": runs}, root)


def series(args) -> int:
    def one(name: str, seed: int) -> None:
        run_to_the_end([sys.executable, __file__, "demo", "--record", "--no-browser", "--name", name, "--seed", str(seed),
                        "--floors", *map(str, args.floors), "--port", str(args.port), "--domain", str(args.domain)])  # fmt: skip

    return run_series(args.seeds, one)


def film(args) -> int:
    video.make(RESULTS, args.map_run, args.run, args.out)
    return 0


MODES = {"check": check, "demo": demo, "series": series, "video": film}


def arguments(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=MODES)
    parser.add_argument("--floors", type=int, nargs="+", default=[1, 2], choices=[1, 2])
    parser.add_argument("--say", help="another instruction")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--seeds", type=int, nargs="+", default=[321, 322, 323, 324, 325])
    parser.add_argument("--name", default="demo")
    parser.add_argument("--record", action="store_true", help="keep what the screen shows, to make a film of it")
    parser.add_argument("--no-browser", dest="browser", action="store_false", help="open no window")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--domain", type=int, default=42)
    parser.add_argument("--map-run", default="map_film", help="a recorded stage1/run.py map")
    parser.add_argument("--run", default="demo", help="a recorded demo that passed")
    parser.add_argument("--out", type=Path, default=RESULTS / "demo.mp4")
    return parser.parse_args(argv)


def main() -> int:
    args = arguments()
    exit_cleanly_when_terminated()
    return MODES[args.mode](args)


if __name__ == "__main__":
    sys.exit(main())
