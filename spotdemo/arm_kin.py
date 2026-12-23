"""Kinematics of Spot's arm, in the base link frame. No simulator needed."""

import json
from pathlib import Path

import numpy as np

from spotdemo.camera import CAMERA_IN_WRIST

ARM_JOINTS = ("arm0_sh0", "arm0_sh1", "arm0_el0", "arm0_el1", "arm0_wr0", "arm0_wr1")
GRIPPER_JOINT = "arm0_f1x"
# Carrying pose: laid back over the body with the wrist folded. The folded pose Spot ships in puts the arm's weight
# in front of the body, and the walking policy, trained without an arm, then walks 40% faster than commanded.
STOW = np.array([0.0, -2.95, 0.10, 0.0, 1.667, 0.0])
GRIPPER_CLOSED = 0.0
# The hand camera at (0.35, 0, 0.70) in the base frame, looking ahead.
LOOK = np.array([0.0, -2.716, 2.035, 0.0, 0.681, 0.0])


def _rotation(axis: np.ndarray, angle: float) -> np.ndarray:
    x, y, z = axis
    k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    m = np.eye(4)
    m[:3, :3] += np.sin(angle) * k + (1 - np.cos(angle)) * (k @ k)
    return m


class ArmKinematics:
    def __init__(self, joints: list[dict], tip: list[float]) -> None:
        if tuple(j["name"] for j in joints) != ARM_JOINTS:
            raise ValueError(f"expected joints {ARM_JOINTS}, got {[j['name'] for j in joints]}")
        self._before = [np.array(j["parent_from_joint"], dtype=float) for j in joints]
        self._after = [np.array(j["joint_from_child"], dtype=float) for j in joints]
        self._axes = [np.array(j["axis"], dtype=float) for j in joints]
        self._tip = np.eye(4)
        self._tip[:3, 3] = tip
        self._camera = np.asarray(CAMERA_IN_WRIST) - tip  # from the fingertip; both point the same way
        self.lower = np.array([j["lower"] for j in joints])
        self.upper = np.array([j["upper"] for j in joints])

    @classmethod
    def from_json(cls, path) -> "ArmKinematics":
        data = json.loads(Path(path).read_text())
        return cls(data["joints"], data["tip"])

    def _walk(self, q) -> tuple[np.ndarray, list[np.ndarray], list[np.ndarray]]:
        pose = np.eye(4)
        origins, axes = [], []
        for before, after, axis, angle in zip(self._before, self._after, self._axes, q):
            pose = pose @ before
            origins.append(pose[:3, 3])
            axes.append(pose[:3, :3] @ axis)
            pose = pose @ _rotation(axis, angle) @ after
        return pose @ self._tip, origins, axes

    def fk(self, q) -> np.ndarray:
        """Pose of the closed fingertip in the base frame; its +X axis is the pointing direction."""
        return self._walk(q)[0]

    def jacobian(self, q) -> np.ndarray:
        """6x6: fingertip linear velocity (rows 0-2) and angular velocity (rows 3-5) per joint."""
        tip, origins, axes = self._walk(q)
        columns = [np.r_[np.cross(a, tip[:3, 3] - o), a] for o, a in zip(origins, axes)]
        return np.array(columns).T

    def ik_step(self, q, target_pos, target_dir, gain=1.0, damping=0.05, max_dq=0.05) -> np.ndarray:
        """One damped least-squares step towards a tip position and pointing direction (roll is free)."""
        q = np.asarray(q, dtype=float)
        tip = self.fk(q)
        forward = tip[:3, 0]
        target_dir = np.asarray(target_dir, dtype=float)
        jac = self.jacobian(q)
        # Rotation about the pointing axis changes nothing we care about, so it is projected out.
        across = np.eye(3) - np.outer(forward, forward)
        a = np.vstack([jac[:3], across @ jac[3:]])
        error = np.r_[np.asarray(target_pos, dtype=float) - tip[:3, 3], np.cross(forward, target_dir)]
        dq = gain * a.T @ np.linalg.solve(a @ a.T + damping**2 * np.eye(6), error)
        largest = np.max(np.abs(dq))
        if largest > max_dq:
            dq *= max_dq / largest
        return np.clip(q + dq, self.lower, self.upper)

    def camera(self, q) -> np.ndarray:
        """Pose of the hand camera in the base frame: x is where it looks, z is up in the picture."""
        pose = self.fk(q)
        pose[:3, 3] += pose[:3, :3] @ self._camera
        return pose

    def look(self, position, direction, start=LOOK) -> np.ndarray | None:
        """Joint angles that put the camera there with an upright picture; None when the arm cannot."""
        forward = np.asarray(direction, dtype=float) / np.linalg.norm(direction)
        left = np.cross((0.0, 0.0, 1.0), forward)
        left /= np.linalg.norm(left)
        wanted = np.c_[forward, left, np.cross(forward, left)]
        q = np.asarray(start, dtype=float)
        for _ in range(300):
            camera, jac = self.camera(q), self.jacobian(q)
            jac[:3] += np.cross(jac[3:].T, camera[:3, :3] @ self._camera).T  # of the camera, not the fingertip
            off = np.asarray(position, dtype=float) - camera[:3, 3]
            turn = 0.5 * np.cross(camera[:3, :3].T, wanted.T).sum(axis=0)
            if np.linalg.norm(off) < 0.003 and np.linalg.norm(turn) < 0.01:
                return q
            dq = jac.T @ np.linalg.solve(jac @ jac.T + 0.05**2 * np.eye(6), np.r_[off, turn])
            q = np.clip(q + dq * min(1.0, 0.05 / max(np.abs(dq).max(), 1e-9)), self.lower, self.upper)
        close = np.linalg.norm(off) < 0.02 and np.linalg.norm(turn) < np.radians(3)
        return q if close and np.trace(camera[:3, :3].T @ wanted) > 0 else None
