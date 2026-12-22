"""Extract Spot's arm joint chain from the official USD into spotdemo/arm_chain.json.

Usage: python scripts/extract_chain.py <path to spot_with_arm.usd>
"""

import json
import sys
from pathlib import Path

import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics

JOINTS = ("arm0_sh0", "arm0_sh1", "arm0_el0", "arm0_el1", "arm0_wr0", "arm0_wr1", "arm0_f1x")
AXES = {"X": [1, 0, 0], "Y": [0, 1, 0], "Z": [0, 0, 1]}


def matrix(pos, quat) -> np.ndarray:
    w, (x, y, z) = quat.GetReal(), quat.GetImaginary()
    m = np.eye(4)
    m[:3, :3] = [
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ]
    m[:3, 3] = pos
    return m


def points_in(prim, frame) -> np.ndarray:
    """All mesh points under prim, in the coordinates of the frame prim."""
    cache = UsdGeom.XformCache()
    to_frame = np.array(cache.GetLocalToWorldTransform(frame).GetInverse()).T
    found = []
    for p in Usd.PrimRange(prim, Usd.TraverseInstanceProxies()):
        if p.IsA(UsdGeom.Mesh):
            pts = np.array(UsdGeom.Mesh(p).GetPointsAttr().Get(), dtype=float)
            m = to_frame @ np.array(cache.GetLocalToWorldTransform(p)).T
            found.append(pts @ m[:3, :3].T + m[:3, 3])
    return np.concatenate(found)


stage = Usd.Stage.Open(sys.argv[1])
by_name = {p.GetName(): p for p in stage.Traverse() if p.IsA(UsdPhysics.RevoluteJoint)}
chain = []
for name in JOINTS:
    j = UsdPhysics.RevoluteJoint(by_name[name])
    child_from_joint = matrix(j.GetLocalPos1Attr().Get(), j.GetLocalRot1Attr().Get())
    chain.append(
        {
            "name": name,
            "parent": j.GetBody0Rel().GetTargets()[0].name,
            "child": j.GetBody1Rel().GetTargets()[0].name,
            "parent_from_joint": matrix(j.GetLocalPos0Attr().Get(), j.GetLocalRot0Attr().Get()).tolist(),
            "joint_from_child": np.linalg.inv(child_from_joint).tolist(),
            "axis": AXES[j.GetAxisAttr().Get()],
            "lower": float(np.radians(j.GetLowerLimitAttr().Get())),
            "upper": float(np.radians(j.GetUpperLimitAttr().Get())),
        }
    )
for a, b in zip(chain, chain[1:]):
    assert a["child"] == b["parent"], (a["child"], b["parent"])

finger = chain.pop()
wrist = stage.GetPrimAtPath(f"/spot/{finger['parent']}")
jaw = stage.GetPrimAtPath(f"/spot/{finger['child']}")
closed = np.array(finger["parent_from_joint"]) @ np.array(finger["joint_from_child"])
jaw_pts = points_in(jaw, jaw) @ closed[:3, :3].T + closed[:3, 3]
pts = np.concatenate([points_in(wrist, wrist), jaw_pts])
front = pts[pts[:, 0] > pts[:, 0].max() - 0.01]  # the fingertip itself, not the whole gripper
tip = [float(pts[:, 0].max()), *((front[:, 1:].min(axis=0) + front[:, 1:].max(axis=0)) / 2).tolist()]
print("gripper bounds", pts.min(axis=0), pts.max(axis=0), "tip", tip)
out = Path(__file__).resolve().parents[1] / "spotdemo" / "arm_chain.json"
out.write_text(json.dumps({"source": "Isaac 6.3 spot_with_arm.usd", "joints": chain, "tip": tip}, indent=1) + "\n")
