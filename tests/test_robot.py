import json

import numpy as np
import pytest

from fakes import MM, FakeFollower, FakeKinematics
from voxjepa.robot import GRIPPER_LIMITS, JOINTS, WRIST_ROLL_LIMITS, Robot, clamp, load_limits

CALIBRATION = {
    "shoulder_pan": {"id": 1, "drive_mode": 0, "homing_offset": -1969, "range_min": 752, "range_max": 3387},
    "shoulder_lift": {"id": 2, "drive_mode": 0, "homing_offset": -747, "range_min": 867, "range_max": 3247},
    "elbow_flex": {"id": 3, "drive_mode": 0, "homing_offset": -1508, "range_min": 884, "range_max": 3084},
    "wrist_flex": {"id": 4, "drive_mode": 0, "homing_offset": -1938, "range_min": 827, "range_max": 3174},
    "wrist_roll": {"id": 5, "drive_mode": 0, "homing_offset": -1979, "range_min": 0, "range_max": 4095},
    "gripper": {"id": 6, "drive_mode": 0, "homing_offset": 765, "range_min": 2041, "range_max": 3501},
}


@pytest.fixture
def limits(tmp_path):
    path = tmp_path / "follower.json"
    path.write_text(json.dumps(CALIBRATION))
    return load_limits(path, margin=3.0)


@pytest.fixture
def robot(limits):
    return Robot(
        port="none",
        id="test",
        cameras={"front": {"index": 0}},
        limits=limits,
        follower=FakeFollower(),
        kinematics=FakeKinematics(),
    )


def test_limits_cover_every_joint(limits):
    assert set(limits) == set(JOINTS)
    half = (3387 - 752) / 2 * 360 / 4095
    assert limits["shoulder_pan"] == pytest.approx((-half + 3.0, half - 3.0))
    assert limits["gripper"] == GRIPPER_LIMITS
    assert limits["wrist_roll"] == WRIST_ROLL_LIMITS


def test_clamp(limits):
    lo, hi = limits["elbow_flex"]
    assert clamp(limits, "elbow_flex", hi + 10) == hi
    assert clamp(limits, "elbow_flex", lo - 10) == lo
    assert clamp(limits, "elbow_flex", 0.0) == 0.0


def test_pose_is_position_euler_and_gripper_closedness(robot):
    robot.follower.q.update(shoulder_pan=10.0, gripper=25.0)
    assert robot.pose() == pytest.approx([10 * MM, 0, 0, 0, 0, 0, 0.75])


def test_move_goes_through_ik_and_updates_gripper(robot):
    robot.move([0.02, -0.01, 0.0, 0, 0, 0, 0.2])  # +20 mm x, -10 mm y, close gripper by 0.2
    sent = robot.follower.sent[-1]
    assert sent["shoulder_pan.pos"] == pytest.approx(20.0)
    assert sent["shoulder_lift.pos"] == pytest.approx(-10.0)
    assert sent["gripper.pos"] == pytest.approx(30.0)


def test_commands_are_clamped_to_limits(robot):
    robot.move([1.0, 0, 0, 0, 0, 0, 1.0])  # 1 m and a full gripper close: far out of range
    sent = robot.follower.sent[-1]
    assert sent["shoulder_pan.pos"] == robot.limits["shoulder_pan"][1]
    assert sent["gripper.pos"] == GRIPPER_LIMITS[0]


def test_frame_comes_from_the_first_camera(robot):
    assert robot.frame().shape == (4, 4, 3)
    assert np.array_equal(robot.joints(), [0, 0, 0, 0, 0, 50])
