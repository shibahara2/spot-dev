"""Stage 2, gate: can the VLM read the simulator's dials? An outside camera looks at them; nothing walks."""

import argparse
import io
import os
import sys
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from isaacsim import SimulationApp

parser = argparse.ArgumentParser()
parser.add_argument("--headless", action="store_true")
parser.add_argument("--name", default="dials")
parser.add_argument("--floor", type=int, default=1)
args = parser.parse_args()
app = SimulationApp({"headless": args.headless})

import isaacsim.core.experimental.utils.app as app_utils
import numpy as np
from PIL import Image

from spotdemo.building import FLOORS
from spotdemo.camera import HAND
from spotdemo.dial import crop_dial, find_dial
from spotdemo.meters import DIAL_M, meters_on
from spotdemo.result import write_result
from spotdemo.sim.building import build
from spotdemo.sim.meters import Dials
from spotdemo.sim.shot import Observer
from spotdemo.sim.world import World
from vlm.client import VlmClient
from vlm.reader import read_meter

VALUES = 12
STAND_M = 0.35
LIMIT = 0.05


def main() -> int:
    World(app)
    build(FLOORS[args.floor].boxes)
    meters = meters_on((args.floor,))
    dials = Dials(meters)
    camera = Observer(size=(HAND.width, HAND.height))
    app_utils.play()  # nothing is rendered before
    app_utils.update_app(steps=20)
    rng, folder = np.random.default_rng(1), Path("results") / args.name
    folder.mkdir(parents=True, exist_ok=True)
    jobs = []
    for meter in meters.values():
        centre, normal = np.array(meter.centre), np.array([np.cos(meter.yaw), np.sin(meter.yaw), 0.0])
        for i, part in enumerate(np.linspace(0.03, 0.97, VALUES)):
            value = meter.low + meter.span * part
            dials.set(meter.name, value)
            crops = []
            for shot in range(3):  # three photos, as the robot would take them
                angle, stand = np.radians(rng.uniform(-8, 8)), STAND_M + rng.uniform(-0.05, 0.05)
                turned = np.array([[np.cos(angle), -np.sin(angle), 0], [np.sin(angle), np.cos(angle), 0], [0, 0, 1]])
                camera.look(centre + stand * turned @ normal, centre)
                for _ in range(8):
                    app.update()
                file = folder / f"{meter.name}_{i:02d}_{shot}.png"
                camera.save(file)
                rgb = np.asarray(Image.open(file))
                dial = find_dial(rgb, (320, 240), HAND.focal_px * DIAL_M / 2 / stand)
                crops.append(crop_dial(rgb, dial) if dial else None)
            if crops[0]:
                Image.open(io.BytesIO(crops[0])).save(folder / f"{meter.name}_{i:02d}_crop.png")
            jobs.append((meter, value, crops))
    client = VlmClient.from_env()

    def read(job):
        meter, value, crops = job
        photos = iter(crops)
        reading = read_meter(client, meter, lambda: next(photos))
        error = abs(reading.value - value) / meter.span if reading.ok else None
        answers = [a.get("value") for a in reading.answers]
        return {"meter": meter.name, "true": value, "read": reading.value, "reason": reading.reason, "error": error,
                "answers": answers, "cropped": sum(c is not None for c in crops)}  # fmt: skip

    with ThreadPoolExecutor(4) as pool:
        rows = list(pool.map(read, jobs))
    errors = [r["error"] for r in rows if r["error"] is not None]
    good = sum(e <= LIMIT for e in errors)
    return write_result(args.name, good == len(rows), {"within_5pct": good, "of": len(rows),
                        "mean": float(np.mean(errors)) if errors else None, "worst": max(errors, default=None),
                        "readings": rows})  # fmt: skip


try:
    code = main()
except Exception:  # noqa: BLE001 - report the failure as an exit code
    traceback.print_exc()
    code = 1
sys.stdout.flush()
sys.stderr.flush()
os._exit(code)
