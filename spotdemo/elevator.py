"""The elevator: where it is, and how its car, doors and button lights behave. No simulator needed.

It knows nothing about the robot except what a real one would: its buttons are pushed, and something is in the doorway.
"""

import math
from dataclasses import replace

from spotdemo.building import FLOORS, SHELL, Box, Pose2D, outline

CAR_X, CAR_Y = (16.25, 18.15), (4.2, 5.8)  # inside the car
DOOR_X, DOOR_Y = 15.9, (4.4, 5.6)  # the face of the closed door towards the hall
DOORWAY_X = (15.9, 16.25)  # what the light curtain watches
DOOR_WIDTH_M = 1.2
CAR_HEIGHT_M, WALL_M = 2.3, 0.04
IN_CAR = Pose2D(17.22, 5.0, 0.0)  # where the robot stands to ride, facing the panel
SPEED, ACCELERATION = 0.5, 0.3
OPENING_S, CLOSING_S = 2.0, 3.0
AFTER_CAR_BUTTON_S = 3.0
STANDING_M = 0.5  # about the height of the robot's body above what it stands on


def _wall(name: str, x: tuple[float, float], y: tuple[float, float]) -> Box:
    middle = (sum(x) / 2, sum(y) / 2, CAR_HEIGHT_M / 2)
    return Box(name, middle, (x[1] - x[0], y[1] - y[0], CAR_HEIGHT_M), (0.70, 0.72, 0.75))


CAR_WALLS: tuple[Box, ...] = (
    _wall("car_back", (CAR_X[1], CAR_X[1] + WALL_M), (CAR_Y[0] - WALL_M, CAR_Y[1] + WALL_M)),
    _wall("car_south", CAR_X, (CAR_Y[0] - WALL_M, CAR_Y[0])),
    _wall("car_north", CAR_X, (CAR_Y[1], CAR_Y[1] + WALL_M)),
)


SHUT_DOOR = next(b for b in SHELL if b.name == "elevator_door")


def door_box(width: float) -> Box:
    """The door when it is open this wide; it slides to the south."""
    x, y, z = SHUT_DOOR.centre
    return replace(SHUT_DOOR, centre=(x, y - width, z))


def in_doorway(pose: Pose2D) -> bool:
    (x0, y0), (x1, y1) = outline(pose).min(0), outline(pose).max(0)
    return x0 < DOORWAY_X[1] and x1 > DOORWAY_X[0] and y0 < DOOR_Y[1] and y1 > DOOR_Y[0]


def ground_under(at: Pose2D, z: float, car_z: float) -> tuple[float, int]:
    """Height of what carries a robot whose body is at z, and its floor; 0 when that is between the floors."""
    if at.x > CAR_X[0] and CAR_Y[0] < at.y < CAR_Y[1]:
        level = next((n for n, f in FLOORS.items() if abs(f.z - car_z) < 0.01), 0)
        return car_z, level
    nearest = min(FLOORS.values(), key=lambda f: abs(f.z + STANDING_M - z))
    return nearest.z, nearest.number


def _floor_of(button: str) -> int:
    return int(button.split("_")[1])


class Elevator:
    """One car for two floors. Buttons: hall_1, hall_2, car_1, car_2."""

    def __init__(self, floor: int = 1, dwell_s: float = 30.0) -> None:
        self.floor, self.dwell_s = floor, dwell_s  # the floor where it stands or that it left last
        self.state = "closed"  # opening, open, closing, moving
        self.z, self.vz = FLOORS[floor].z, 0.0
        self.opening = {n: 0.0 for n in FLOORS}
        self.lit: set[str] = set()
        self._left = 0.0  # until the door closes
        self._target, self._under_way = floor, 0.0

    def press(self, button: str) -> None:
        self.lit.add(button)
        if self.state == "moving":
            return
        if _floor_of(button) == self.floor:
            if self.state == "closing":
                self.state = "opening"
            self._left = self.dwell_s
        elif button.startswith("car"):
            self._left = min(self._left, AFTER_CAR_BUTTON_S)

    def step(self, dt: float, doorway_busy: bool) -> None:
        getattr(self, f"_{self.state}")(dt, doorway_busy)

    def _closed(self, dt: float, busy: bool) -> None:
        wanted = {_floor_of(b) for b in self.lit}
        if self.floor in wanted:
            self.state = "opening"
        elif wanted:
            self.state, self._target, self._under_way = "moving", min(wanted), 0.0

    def _opening(self, dt: float, busy: bool) -> None:
        width = self.opening[self.floor] + DOOR_WIDTH_M / OPENING_S * dt
        self.opening[self.floor] = min(width, DOOR_WIDTH_M)
        if width >= DOOR_WIDTH_M:
            going = any(b.startswith("car") and _floor_of(b) != self.floor for b in self.lit)
            self.state, self._left = "open", min(self.dwell_s, AFTER_CAR_BUTTON_S) if going else self.dwell_s

    def _open(self, dt: float, busy: bool) -> None:
        if busy:
            return
        self._left -= dt
        if self._left <= 0:
            self.state = "closing"
            self.lit -= {f"hall_{self.floor}", f"car_{self.floor}"}

    def _closing(self, dt: float, busy: bool) -> None:
        if busy:
            self.state = "opening"
            return
        width = self.opening[self.floor] - DOOR_WIDTH_M / CLOSING_S * dt
        self.opening[self.floor] = max(width, 0.0)
        if width <= 0:
            self.state = "closed"

    def _moving(self, dt: float, busy: bool) -> None:
        """Speed up, cruise, slow down; z follows from the time under way."""
        start, end = FLOORS[self.floor].z, FLOORS[self._target].z
        way, up = abs(end - start), math.copysign(1.0, end - start)
        ramp = min(SPEED / ACCELERATION, math.sqrt(way / ACCELERATION))
        top = ACCELERATION * ramp
        total = 2 * ramp + (way - top * ramp) / top
        self._under_way += dt
        t = self._under_way
        if t >= total:
            self.floor, self.z, self.vz, self.state = self._target, end, 0.0, "opening"
        elif t <= ramp:
            self.z, self.vz = start + up * ACCELERATION * t * t / 2, up * ACCELERATION * t
        elif t <= total - ramp:
            self.z, self.vz = start + up * top * (t - ramp / 2), up * top
        else:
            self.z, self.vz = end - up * ACCELERATION * (total - t) ** 2 / 2, up * ACCELERATION * (total - t)
