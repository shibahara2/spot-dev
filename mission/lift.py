"""Change floors with the elevator: call it, get in, choose the floor, get out, and check where that is.

It learns about the elevator only what a passenger can see: the lamps of its buttons, the gap of its door, its walls.
"""

import json
from collections.abc import Callable
from pathlib import Path

import numpy as np

from mission.press import press_button
from spotdemo.boarding import (
    DoorWatch,
    car_is_free,
    door_gap,
    hall_points,
    nudge,
    pose_in_car,
    steer,
    way_out_is_free,
)
from spotdemo.building import FLOORS, FOOTPRINT, Pose2D
from spotdemo.elevator import DOOR_X, IN_CAR
from spotdemo.floor_match import share
from spotdemo.map_eval import load_map
from spotdemo.odometry import wrap
from spotdemo.pose import to_map

RIDE_S, DOOR_S = 300.0, 60.0  # for the whole change, and for one wait at the door
TRIES = 3
LINE_X = DOOR_X - 0.10  # the nose must not pass this unless the door is open
NOSE_M = float(FOOTPRINT[:, 0].max())
OFF_M, OFF_RAD = 0.15, np.radians(8)
SEEN_NEAR_M = 0.30  # a place by the car's walls that is further from the odometry's is a wrong match
MIN_FIT = 0.7
MAPS = Path(__file__).resolve().parents[1] / "maps"


def fits_from_files() -> Callable[[np.ndarray, Pose2D], dict[int, float]]:
    """A function that tells how well points, seen from a pose in the building, fit the map of each floor."""
    maps = {}
    for number in FLOORS:
        origin = Pose2D(**json.loads((MAPS / f"floor{number}_origin.json").read_text()))
        maps[number] = (origin, load_map(MAPS / f"floor{number}.yaml"))

    def fits(points: np.ndarray, pose: Pose2D) -> dict[int, float]:
        return {n: share(points, to_map(pose, origin), *drawn) for n, (origin, drawn) in maps.items()}

    return fits


class _Failed(Exception):
    """Carries the reason."""


class _Track:
    """Follows the robot by its odometry from a place that is known."""

    def __init__(self, at: Pose2D, odom: Pose2D) -> None:
        self._at, self._odom = at, odom

    def now(self, odom: Pose2D) -> Pose2D:
        turn = wrap(self._at.yaw - self._odom.yaw)
        dx, dy, c, s = odom.x - self._odom.x, odom.y - self._odom.y, np.cos(turn), np.sin(turn)
        return Pose2D(self._at.x + dx * c - dy * s, self._at.y + dx * s + dy * c, wrap(odom.yaw + turn))


class Lift:
    """robot is a SpotRobot. press(button, at) returns why the lamp did not come on, or None; see press_button.

    on_step is told what begins: call, board, choose, ride, leave.
    """

    def __init__(self, robot, press: Callable[[str, Pose2D | None], str | None] | None = None, fits=None,
                 on_step: Callable[[str], None] = lambda step: None) -> None:  # fmt: skip
        self._on_step = on_step
        self._robot, self._nav = robot, robot.navigator
        self._press = press or (lambda button, at: press_button(robot, button, at))
        self._fits = fits or fits_from_files()
        self._end, self._track = 0.0, None
        self._before: Pose2D | None = None  # the odometry when the last scan began
        self._gap, self._turned_back = 0.0, []
        # what was tried: from, to, reason, begun, t, where it believes to be, and when it turned back at the door
        self.rides: list[dict] = []

    def press(self, button: str) -> str | None:
        """Press one button from where the robot stands. In the car it knows its place by the walls."""
        at = None
        if self._robot.at == "car":
            seen = self._nav.scan()
            if seen is None:
                return "localization_lost"
            at = self._track.now(seen[1])
        return self._press(button, at)

    def change_floor(self, floor: int) -> str | None:
        """None when the robot stands before the elevator on that floor; otherwise the reason.

        After a failure in the car the robot stays in it, and the next call goes on from there.
        """
        robot = self._robot
        if robot.floor is None:
            return "localization_lost"
        if robot.floor == floor and robot.at != "car":
            return None
        self._nav.catch_up()
        here, begun = robot.floor, self._nav.now()
        self._turned_back = []
        reason = self._change(floor)
        t, at = self._nav.now(), self._nav.pose()
        place = {"x": at.x, "y": at.y, "yaw": at.yaw} if at else {"x": None, "y": None, "yaw": None}
        self.rides.append({"from": here, "to": floor, "reason": reason, "begun": begun, "t": t, "turned_back": self._turned_back} | place)
        return reason

    def _change(self, floor: int) -> str | None:
        robot, self._end = self._robot, self._nav.now() + RIDE_S
        try:
            if robot.at != "car":
                self._board()
            self._ride(floor)
            self._get_out(floor)
            self._check(floor)
        except _Failed as failure:
            return str(failure)
        finally:
            self._nav.drive(0.0, 0.0, 0.0)
        return None

    # Small steps; each raises _Failed.

    def _look(self) -> tuple[np.ndarray, Pose2D]:
        """The next scan, and the robot's odometry with it."""
        if self._nav.fallen:
            raise _Failed("fell")
        if self._nav.now() > self._end:
            raise _Failed("timeout")
        seen = self._nav.scan()
        if seen is None:
            raise _Failed("localization_lost")
        if self._nav.fallen:
            raise _Failed("fell")
        scan, odom, self._before = seen
        return scan, odom

    def _watch(self, watch: DoorWatch, scan: np.ndarray, odom: Pose2D) -> str:
        """What the door does by this scan."""
        self._gap = door_gap(scan, self._track.now(odom), self._track.now(self._before))
        return watch.update(self._nav.now(), self._gap)

    def _stop(self) -> None:
        self._nav.drive(0.0, 0.0, 0.0)
        if not self._nav.wait_until_still():
            raise _Failed("fell" if self._nav.fallen else "still_moving")

    def _go(self, point: str) -> None:
        if self._nav.now() > self._end:
            raise _Failed("timeout")
        result = self._robot.go_to(point)
        if not result.ok:
            raise _Failed(result.reason)

    def _push(self, button: str) -> None:
        reason = self.press(button)
        self._nav.catch_up()  # it did not listen meanwhile
        if reason:
            raise _Failed(reason)

    def _wait_for(self, state: str, watch: DoorWatch) -> bool:
        """Stand and watch the door. False when it takes too long."""
        until = self._nav.now() + DOOR_S
        while self._nav.now() < until:
            scan, odom = self._look()
            if self._watch(watch, scan, odom) == state:
                return True
        return False

    def _follow_here(self) -> None:
        """Start following from where the localization believes the robot to be."""
        _, odom = self._look()
        at = self._nav.pose()
        if at is None:
            raise _Failed("localization_lost")
        self._track = _Track(at, odom)

    # The parts of the way.

    def _board(self) -> None:
        for _ in range(TRIES):
            self._on_step("call")
            self._go("elevator_call")
            self._push(f"hall_{self._robot.floor}")
            self._on_step("board")
            self._go("elevator")
            self._follow_here()
            watch = DoorWatch()
            while self._wait_for("open", watch):
                if not self._car_is_there():
                    break
                if self._enter(watch):
                    self._stand_in_the_middle()
                    return
                if not self._still_opening(watch):
                    break
        raise _Failed("door_missed")

    def _still_opening(self, watch: DoorWatch) -> bool:
        """After the door has begun to move: whether it opens again. A shut door has to be called."""
        while True:
            scan, odom = self._look()
            state = self._watch(watch, scan, odom)
            if state != "moving":
                return state == "open"

    def _car_is_there(self) -> bool:
        """Whether anything at all is behind the open door."""
        scan, odom = self._look()
        at = self._track.now(odom)
        return self._place(scan, odom) is not None or not car_is_free(scan, at)

    def _enter(self, watch: DoorWatch) -> bool:
        """Walk into the car. False: the door moved before the robot was in the doorway, and it has gone back."""
        scan, odom = self._look()
        place = self._place(scan, odom)
        if place is None or not car_is_free(scan, place):
            raise _Failed("car_blocked")
        self._track = _Track(place, odom)
        watch.seen_from_elsewhere(door_gap(scan, place))
        while True:
            at = self._track.now(self._nav.odometry())  # the scan may be older
            state = self._watch(watch, scan, odom) if at.x < LINE_X - NOSE_M else "in"
            if state not in ("open", "in"):
                self._turned_back.append({"t": self._nav.now(), "x": at.x, "gap_m": self._gap})
                self._stop()
                self._back_to_the_hall()
                return False
            if state == "in":
                self._robot.at = "car"  # from here on there is no turning back
            told = steer(at, IN_CAR, backwards=False)
            if told is None:
                self._stop()
                return True
            self._nav.drive(*told)
            scan, odom = self._look()

    def _place(self, scan: np.ndarray, odom: Pose2D) -> Pose2D | None:
        """By the car's walls."""
        guess = self._track.now(odom)
        found = pose_in_car(scan, guess)
        if found is None or np.hypot(found.x - guess.x, found.y - guess.y) > SEEN_NEAR_M:
            return None
        return found

    def _walk(self, command) -> None:
        """Follow command(pose) until it returns None, then stand."""
        while True:
            self._look()
            told = command(self._track.now(self._nav.odometry()))
            if told is None:
                return self._stop()
            self._nav.drive(*told)

    def _back_to_the_hall(self) -> None:
        self._walk(lambda at: steer(at, FLOORS[1].points["elevator"], backwards=True))

    def _stand_in_the_middle(self) -> None:
        for attempt in range(TRIES):
            scan, odom = self._look()
            at = self._place(scan, odom)
            if at is None:
                raise _Failed("off_target")
            self._track = _Track(at, odom)
            if np.hypot(at.x - IN_CAR.x, at.y - IN_CAR.y) <= OFF_M and abs(wrap(at.yaw - IN_CAR.yaw)) <= OFF_RAD:
                return
            if attempt < TRIES - 1:
                self._walk(lambda at: nudge(at, IN_CAR))
        raise _Failed("off_target")

    def _ride(self, floor: int) -> None:
        """Nothing here tells the robot to move: it stands from the push until the door is open."""
        self._on_step("choose")
        self._stand_in_the_middle()
        self._push(f"car_{floor}")
        self._on_step("ride")
        if self._arrived(floor):
            return
        self._push(f"car_{floor}")  # it may have been there before anybody looked; then this opens the door again
        if not self._arrived(floor):
            raise _Failed("door_timeout")

    def _arrived(self, floor: int) -> bool:
        """Stand until the door opens on that floor. False when it takes too long.

        A door that has been open since the push may be that of the floor left or, after a slow push, of the floor
        wanted. What lies outside tells which.
        """
        watch, shut, until = DoorWatch(), False, self._nav.now() + DOOR_S
        while self._nav.now() < until:
            scan, odom = self._look()
            state = self._watch(watch, scan, odom)
            shut = shut or state == "closed"
            if state == "open" and (shut or self._outside(scan, odom) == floor):
                return True
        return False

    def _outside(self, scan: np.ndarray, odom: Pose2D) -> int:
        """The floor that looks most like what is seen through the open door."""
        at = self._track.now(odom)
        fits = self._fits(hall_points(scan, at), at)
        return max(fits, key=fits.get)

    def _get_out(self, floor: int) -> None:
        self._on_step("leave")
        for _ in range(TRIES):
            self._stand_in_the_middle()
            scan, odom = self._look()
            at = self._track.now(odom)
            if door_gap(scan, at) >= 1.0 and way_out_is_free(scan, at):
                self._back_to_the_hall()
                return
            self._push(f"car_{floor}")  # keeps the door open, or opens it again
            if not self._wait_for("open", DoorWatch()):
                raise _Failed("door_timeout")
        raise _Failed("exit_blocked")

    def _check(self, floor: int) -> None:
        """Take the new map, and make sure that it is the right one."""
        scan, odom = self._look()
        at = self._track.now(odom)
        problem = self._nav.use_floor(floor, at)
        if problem:
            self._lost(problem)
        scan, _ = self._look()
        at = self._nav.pose()
        if at is None:
            self._lost("localization_lost")
        fits = self._fits(hall_points(scan, at), at)
        if fits[floor] < MIN_FIT or max(fits, key=fits.get) != floor:
            self._lost("wrong_floor")
        self._robot.floor, self._robot.at = floor, "elevator"

    def _lost(self, reason: str) -> None:
        self._robot.floor = self._robot.at = None
        raise _Failed(reason)
