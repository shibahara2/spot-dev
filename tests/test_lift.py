"""change_floor against the real rules of the elevator, with a robot that is only a pose."""

import numpy as np
import pytest

from mission.lift import Lift
from nav.watch import GoResult
from spotdemo.building import FLOORS, Box, Pose2D
from spotdemo.elevator import CAR_WALLS, IN_CAR, Elevator, door_box, in_doorway
from spotdemo.floor_match import share
from spotdemo.odometry import wrap
from spotdemo.scan import ideal_scan
from tests.test_floor_match import ORIGIN, RESOLUTION, drawn

DT = 0.1  # one scan
MAPS = {n: drawn(f) for n, f in FLOORS.items()}
CRATE = Box("crate", (17.4, 5.0, 0.25), (0.5, 0.5, 0.5), (1, 1, 1))


def fits(points, pose):
    return {n: share(points, pose, grid, RESOLUTION, ORIGIN) for n, grid in MAPS.items()}


class World:
    """The elevator, and the robot's true place."""

    def __init__(self, floor=1, car_at=1, dwell_s=30.0, crate=False, walk_s=10.0):
        self.lift, self.t, self.rng = Elevator(car_at, dwell_s), 0.0, np.random.default_rng(0)
        self.at, self.level = FLOORS[floor].points["elevator"], floor
        self.speed, self.crate, self.walk_s = (0.0, 0.0, 0.0), crate, walk_s
        self.moved_while_riding, self.entered_while_not_open = 0.0, 0

    def in_car(self):
        return self.at.x > 16.25

    def run(self, seconds):
        for _ in range(round(seconds / DT)):
            before = self.at
            vx, vy, wz = self.speed
            c, s = np.cos(self.at.yaw), np.sin(self.at.yaw)
            self.at = Pose2D(self.at.x + (vx * c - vy * s) * DT, self.at.y + (vx * s + vy * c) * DT, self.at.yaw + wz * DT)
            here = self.in_car() or abs(FLOORS[self.level].z - self.lift.z) < 0.01
            busy = here and in_doorway(self.at)
            if busy and not in_doorway(before) and max(self.lift.opening.values()) < 1.15:
                self.entered_while_not_open += 1
            for _ in range(5):
                self.lift.step(DT / 5, busy)
            if self.in_car():
                self.level = self.lift.floor
                if self.lift.vz:
                    self.moved_while_riding += abs(vx) + abs(vy) + abs(wz)
            self.t += DT

    def boxes(self):
        car_here = self.in_car() or abs(FLOORS[self.level].z - self.lift.z) < 0.01
        walls = [b for b in FLOORS[self.level].boxes if b.name != "elevator_door"]
        car = [*CAR_WALLS, *([CRATE] if self.crate else [])] if car_here else []
        width = self.lift.opening[self.level] if car_here else 0.0
        return [*walls, door_box(width), *car]


class FakeNavigator:
    def __init__(self, world):
        self.world, self.floor, self.fallen, self.told = world, world.level, False, []
        self.believed_on, self.scans, self.late = [], [], 0  # scans that a new one waits for

    def now(self):
        return self.world.t

    def catch_up(self):
        pass

    def pose(self):
        at = self.world.at
        return Pose2D(at.x + 0.04, at.y - 0.03, at.yaw + 0.02)

    def scan(self):
        self.world.run(DT)
        odom = self.odometry()
        seen = ideal_scan(self.world.at, self.world.boxes()) + self.world.rng.normal(0, 0.01, 720)
        self.scans = [*self.scans, (seen, odom, odom)][-1 - self.late :]  # all beams at once
        return self.scans[0]

    def odometry(self):
        at, turned = self.world.at, 0.7  # the odometry's frame is another one
        c, s = np.cos(turned), np.sin(turned)
        return Pose2D(3 + at.x * c - at.y * s, -2 + at.x * s + at.y * c, wrap(at.yaw + turned))

    def drive(self, vx, vy, wz):
        self.world.speed = (vx, vy, wz)

    def wait_until_still(self):
        self.world.speed = (0.0, 0.0, 0.0)
        for _ in range(round(1.0 / DT)):
            self.scan()
        return True

    def use_floor(self, floor, believed):
        self.floor = floor
        self.believed_on.append((floor, believed, self.world.at))


class FakeRobot:
    def __init__(self, world, dead=()):
        self.world, self.navigator, self.dead = world, FakeNavigator(world), set(dead)
        self.at, self.floor, self.pressed, self.went = "elevator", world.level, [], []

    def now(self):
        return self.world.t

    @property
    def hand(self):
        return self.navigator

    def go_to(self, point):
        self.world.speed = (0.0, 0.0, 0.0)
        self.world.run(self.world.walk_s)
        self.world.at, self.at = FLOORS[self.world.level].points[point], point
        self.went.append(point)
        return GoResult(True, None, self.world.walk_s)

    def press(self, button, at):
        if button.startswith("car"):  # by the walls of the car, not by the navigation
            real = self.world.at
            assert np.hypot(at.x - real.x, at.y - real.y) < 0.03 and abs(at.yaw - real.yaw) < 0.03
        else:
            assert at is None
        assert self.world.speed == (0.0, 0.0, 0.0)
        self.pressed.append(button)
        self.world.run(8.0)
        near = self.world.in_car() if button.startswith("car") else self.at == "elevator_call"
        assert near and button in ("car_1", "car_2", f"hall_{self.world.level}")
        if button in self.dead:
            return "button_failed"
        self.world.lift.press(button)
        self.world.run(3.0)
        return None


def lift_for(robot):
    return Lift(robot, press=robot.press, fits=fits)


@pytest.mark.parametrize("car_at", [1, 2])
def test_up_and_down_again(car_at):
    robot = FakeRobot(World(car_at=car_at))
    lift = lift_for(robot)
    for target in (2, 1):
        assert lift.change_floor(target) is None
        assert (robot.floor, robot.world.level, robot.navigator.floor, robot.at) == (target, target, target, "elevator")
        assert abs(robot.world.at.x - 14.6) < 0.15 and abs(robot.world.at.y - 5.0) < 0.15
        _, believed, real = robot.navigator.believed_on[-1]
        assert np.hypot(believed.x - real.x, believed.y - real.y) < 0.06
    assert robot.world.moved_while_riding == 0 and robot.world.entered_while_not_open == 0
    assert robot.pressed == ["hall_1", "car_2", "hall_2", "car_1"]
    assert [(r["from"], r["to"], r["reason"]) for r in lift.rides] == [(1, 2, None), (2, 1, None)]
    assert [r["turned_back"] for r in lift.rides] == [[], []]
    assert lift.rides[0]["begun"] < lift.rides[0]["t"] <= lift.rides[1]["begun"] and abs(lift.rides[1]["x"] - 14.6) < 0.2


def test_being_there_already_is_nothing_to_do():
    robot = FakeRobot(World())
    assert lift_for(robot).change_floor(1) is None
    assert robot.went == robot.pressed == []


def test_it_does_not_enter_while_the_door_closes():
    robot = FakeRobot(World(dwell_s=12.0))  # it begins to close as the robot sets off
    robot.world.walk_s = 9.0
    reason = lift_for(robot).change_floor(2)
    assert robot.world.entered_while_not_open == 0
    assert (reason is None) == (robot.world.level == 2) and (reason in (None, "door_missed"))
    assert robot.pressed.count("hall_1") > 1


def test_after_three_missed_doors_it_gives_up():
    robot = FakeRobot(World(dwell_s=2.0))
    assert lift_for(robot).change_floor(2) == "door_missed"
    assert robot.pressed == ["hall_1"] * 3 and robot.at == "elevator" and robot.world.at.x < 15.0


def test_a_door_that_never_opens_is_given_up():
    robot = FakeRobot(World(car_at=2))
    robot.world.lift.press = lambda button: None  # lit, but nothing comes
    assert lift_for(robot).change_floor(2) == "door_missed"
    assert robot.world.at.x < 15.0


def test_a_box_in_the_car_keeps_it_out():
    robot = FakeRobot(World(crate=True))
    assert lift_for(robot).change_floor(2) == "car_blocked"
    assert robot.at == "elevator" and robot.world.at.x < 15.0 and robot.world.speed == (0.0, 0.0, 0.0)


def test_the_wrong_floor_is_noticed():
    robot = FakeRobot(World())
    real, robot.world.lift.press = robot.world.lift.press, None
    # whatever is pressed in the car, the door closes and opens again on the same floor
    def press(button):
        if button == "car_2":
            robot.world.lift._left, press.again = 1.0, True
        else:
            real(button)
    robot.world.lift.press = press
    step = robot.world.lift.step
    def stepping(dt, busy):
        step(dt, busy)
        if getattr(press, "again", False) and robot.world.lift.state == "closed":
            press.again = False
            real("car_1")
    robot.world.lift.step = stepping
    assert lift_for(robot).change_floor(2) == "wrong_floor"
    assert robot.floor is None and robot.at is None
    assert lift_for(robot).change_floor(1) == "localization_lost"


def test_a_failure_in_the_car_can_be_resumed():
    robot = FakeRobot(World(), dead={"car_2"})
    lift = lift_for(robot)
    assert lift.change_floor(2) == "button_failed"
    assert robot.at == "car" and robot.world.in_car() and robot.world.speed == (0.0, 0.0, 0.0)
    robot.dead.clear()
    assert lift.change_floor(2) is None
    assert robot.world.level == robot.floor == 2 and robot.pressed.count("hall_1") == 1


def test_it_can_leave_the_car_where_it_got_in():
    robot = FakeRobot(World(), dead={"car_2"})
    lift = lift_for(robot)
    assert lift.change_floor(2) == "button_failed"
    assert lift.change_floor(1) is None
    assert robot.world.level == robot.floor == 1 and robot.at == "elevator"


def test_a_fall_ends_it_at_once():
    robot = FakeRobot(World())
    run = robot.world.run

    def falling(seconds):
        run(seconds)
        robot.navigator.fallen = robot.world.at.x > 15.5
    robot.world.run = falling
    assert lift_for(robot).change_floor(2) == "fell"
    assert robot.world.speed == (0.0, 0.0, 0.0) and "car_2" not in robot.pressed


def test_a_lidar_that_goes_silent_stops_it():
    robot = FakeRobot(World())
    scan = robot.navigator.scan
    robot.navigator.scan = lambda: None if robot.world.at.x > 15.5 else scan()
    assert lift_for(robot).change_floor(2) == "localization_lost"
    assert robot.world.speed == (0.0, 0.0, 0.0)


def test_a_walk_that_fails_is_told():
    robot = FakeRobot(World())
    robot.go_to = lambda point: GoResult(False, "unreachable", 3.0)
    assert lift_for(robot).change_floor(2) == "unreachable"


def test_it_ends_in_time():
    robot = FakeRobot(World(walk_s=90.0, dwell_s=2.0))
    assert lift_for(robot).change_floor(2) == "timeout"
    assert robot.world.t < 420


def test_a_single_button_can_be_pressed_in_the_car_long_after_a_ride():
    robot = FakeRobot(World(), dead=["car_2"])
    lift = lift_for(robot)
    assert lift.change_floor(2) == "button_failed" and robot.at == "car"
    robot.world.run(400.0)  # the VLM thinks; the time for the ride is long over
    robot.dead.clear()
    assert lift.press("car_2") is None


def test_scans_that_come_late_do_not_make_it_overshoot():
    """In Isaac Sim the clouds come 0.4 s late after some minutes. The odometry does not."""
    robot = FakeRobot(World())
    robot.navigator.late = 4
    lift, furthest, drive = lift_for(robot), [], robot.navigator.drive
    robot.navigator.drive = lambda *v: furthest.append(robot.world.at.x) or drive(*v)
    assert lift.change_floor(2) is None and robot.world.entered_while_not_open == 0
    assert max(furthest) < IN_CAR.x and min(x for x in furthest if x > 0) > 14.5


def pressing(robot, after):
    """press, but with so many seconds between the lamp and the arm being put away."""
    def press(button, at):
        robot.pressed.append(button)
        robot.world.run(8.0)
        robot.world.lift.press(button)
        robot.world.run(after if button.startswith("car") else 3.0)
        return None
    return press


@pytest.mark.parametrize("after", [0.5, 6.0, 9.0, 14.0, 18.0, 25.0, 45.0])
def test_a_push_that_takes_long_does_not_lose_the_ride(after):
    """By then the car may have arrived, and even have shut its door again."""
    robot = FakeRobot(World())
    lift = Lift(robot, press=pressing(robot, after), fits=fits)
    assert lift.change_floor(2) is None
    assert robot.world.level == robot.floor == 2 and robot.world.moved_while_riding == 0


def test_a_button_that_worked_though_its_lamp_was_missed():
    robot = FakeRobot(World())
    lift, press = lift_for(robot), robot.press
    lift._press = lambda button, at: press(button, at) or ("button_failed" if button == "car_2" else None)
    assert lift.change_floor(2) == "button_failed"
    robot.world.run(15.0)
    lift._press = press
    assert lift.change_floor(2) is None and robot.floor == 2


@pytest.mark.parametrize("floor, after", [(2, 3.0), (1, 0.5), (1, 3.0)])
def test_after_a_blocked_way_out_it_goes_on_from_the_car(floor, after):
    robot = FakeRobot(World())
    crate, boxes = Box("crate", (14.9, 5.0, 0.5), (0.5, 0.5, 1.0), (1, 1, 1)), robot.world.boxes
    robot.world.boxes = lambda: [*boxes(), *([crate] if robot.world.level == 2 else [])]
    lift = Lift(robot, press=pressing(robot, after), fits=fits)
    assert lift.change_floor(2) == "exit_blocked" and robot.world.in_car()
    robot.world.boxes = boxes
    assert lift.change_floor(floor) is None and robot.world.level == robot.floor == floor


def test_an_open_door_without_a_car_is_called_again():
    robot = FakeRobot(World())
    boxes, calls = robot.world.boxes, lambda: robot.pressed.count("hall_1")
    shell = [b for b in FLOORS[1].boxes if b.name != "elevator_door"]
    robot.world.boxes = lambda: [*shell, door_box(1.2)] if calls() == 1 and not robot.world.in_car() else boxes()
    assert lift_for(robot).change_floor(2) is None
    assert calls() == 2 and robot.floor == 2


def test_an_elevator_whose_car_never_comes_is_given_up():
    robot = FakeRobot(World())
    shell = [b for b in FLOORS[1].boxes if b.name != "elevator_door"]
    robot.world.boxes = lambda: [*shell, door_box(1.2)]
    assert lift_for(robot).change_floor(2) == "door_missed"
    assert robot.at == "elevator" and robot.world.at.x < 15.0


def test_the_lift_tells_its_steps_in_order():
    robot, steps = FakeRobot(World(), dead={"car_2"}), []
    lift = Lift(robot, press=robot.press, fits=fits, on_step=steps.append)
    assert lift.change_floor(2) == "button_failed" and steps == ["call", "board", "choose"]
    robot.dead.clear()
    steps.clear()  # it goes on from the car
    assert lift.change_floor(2) is None and steps == ["choose", "ride", "leave"]


def test_a_second_call_is_told_again():
    robot, steps = FakeRobot(World(dwell_s=1.0)), []
    Lift(robot, press=robot.press, fits=fits, on_step=steps.append).change_floor(2)
    assert steps[:4] == ["call", "board", "call", "board"]


def test_it_does_not_speak_of_the_button_while_it_still_walks_there():
    robot, told = FakeRobot(World()), []
    go = robot.go_to
    robot.go_to = lambda point: told.append(point) or go(point)
    Lift(robot, press=robot.press, fits=fits, on_step=told.append).change_floor(2)
    assert told[:3] == ["elevator_call", "call", "board"]
