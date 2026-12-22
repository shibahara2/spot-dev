"""Stage 0, check 1: Isaac Sim starts, steps, and renders on this machine."""

import argparse
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from isaacsim import SimulationApp

parser = argparse.ArgumentParser()
parser.add_argument("--headless", action="store_true")
args = parser.parse_args()
app = SimulationApp({"headless": args.headless})

import isaacsim.core.experimental.utils.app as app_utils
import isaacsim.core.experimental.utils.stage as stage_utils
import torch
from isaacsim.storage.native import get_assets_root_path

from spotdemo.result import write_result
from spotdemo.sim.shot import Observer

FRAMES = 500

stage_utils.set_stage_units(meters_per_unit=1.0)
stage_utils.add_reference_to_stage(
    get_assets_root_path() + "/Isaac/Environments/Grid/default_environment.usd", "/World/Ground"
)
observer = Observer()
observer.look((4, 4, 2), (0, 0, 0))
app_utils.play()
start = time.monotonic()
for _ in range(FRAMES):
    app.update()
wall = time.monotonic() - start
brightness = observer.save("results/boot.png")
code = write_result(
    "boot" if args.headless else "boot_gui",
    brightness > 5.0,
    {"frames": FRAMES, "wall_s": round(wall, 2), "gpu_name": torch.cuda.get_device_name(0), "brightness": brightness},
)
sys.stdout.flush()
os._exit(code)  # app.close() can end the process with status 0
