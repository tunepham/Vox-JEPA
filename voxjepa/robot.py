"""Boxes 5-6: LeRobot wrapper for the SO-101 follower (IK, clamp, send, get frames).

Poses and actions use the V-JEPA 2-AC convention: 7 numbers,
``[x, y, z, roll, pitch, yaw, gripper]`` with metres, radians (extrinsic xyz euler) and
gripper closedness in 0..1. An action is a delta on a pose.
"""

import json
import pathlib

import numpy as np
from scipy.spatial.transform import Rotation

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]

CALIBRATION_DIR = pathlib.Path.home() / ".cache/huggingface/lerobot/calibration/robots/so_follower"
MARGIN = 3.0  # degrees kept clear of each calibrated end stop
GRIPPER_LIMITS = (2.0, 98.0)  # percent
WRIST_ROLL_LIMITS = (-150.0, 150.0)  # degrees; calibrated range is the full turn

Limits = dict[str, tuple[float, float]]


def calibration_path(robot_id: str) -> pathlib.Path:
    return CALIBRATION_DIR / f"{robot_id}.json"


def load_limits(path: pathlib.Path, margin: float = MARGIN) -> Limits:
    """Return ``{joint: (lo, hi)}`` in degrees (gripper in percent) from a lerobot calibration file."""
    cal = json.loads(pathlib.Path(path).read_text())
    limits: Limits = {}
    for name, c in cal.items():
        if name == "gripper":
            limits[name] = GRIPPER_LIMITS
        else:
            half = (c["range_max"] - c["range_min"]) / 2 * 360 / 4095
            limits[name] = (-half + margin, half - margin)
    limits["wrist_roll"] = WRIST_ROLL_LIMITS
    return limits


def clamp(limits: Limits, joint: str, value: float) -> float:
    lo, hi = limits[joint]
    return max(lo, min(hi, value))


class Robot:
    """SO-101 follower plus its cameras.

    ``follower`` and ``kinematics`` can be injected (tests, simulation); otherwise they are
    built from lerobot on ``connect()``.
    """

    def __init__(
        self,
        port: str,
        id: str,
        cameras: dict[str, dict] | None = None,
        urdf_path: str | None = None,
        ee_frame: str = "gripper_frame_link",
        max_relative_target: float | None = None,
        limits: Limits | None = None,
        follower=None,
        kinematics=None,
    ):
        self.port = port
        self.id = id
        self.cameras = cameras or {}
        self.urdf_path = urdf_path
        self.ee_frame = ee_frame
        self.max_relative_target = max_relative_target
        self.limits = limits if limits is not None else load_limits(calibration_path(id))
        self.follower = follower
        self.kinematics = kinematics

    def connect(self) -> None:
        if self.follower is None:
            from lerobot.cameras.opencv import OpenCVCameraConfig
            from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

            cams = {
                name: OpenCVCameraConfig(
                    index_or_path=c["index"], width=c.get("width"), height=c.get("height"), fps=c.get("fps")
                )
                for name, c in self.cameras.items()
            }
            self.follower = SO101Follower(
                SO101FollowerConfig(
                    port=self.port, id=self.id, cameras=cams, max_relative_target=self.max_relative_target
                )
            )
        if self.kinematics is None and self.urdf_path:
            from lerobot.model.kinematics import RobotKinematics

            self.kinematics = RobotKinematics(
                urdf_path=str(self.urdf_path), target_frame_name=self.ee_frame, joint_names=JOINTS
            )
        self.follower.connect()

    def disconnect(self) -> None:
        self.follower.disconnect()

    def joints(self) -> np.ndarray:
        """Joint positions in ``JOINTS`` order: degrees, gripper in percent open."""
        obs = self.follower.get_observation()
        return np.array([obs[f"{j}.pos"] for j in JOINTS], dtype=float)

    def frame(self, camera: str | None = None) -> np.ndarray:
        """Latest RGB frame (H, W, 3 uint8) from ``camera``, default the first configured one."""
        camera = camera or next(iter(self.cameras))
        return self.follower.get_observation()[camera]

    def pose(self) -> np.ndarray:
        """Current end-effector pose (forward kinematics)."""
        q = self.joints()
        T = self.kinematics.forward_kinematics(q)
        euler = Rotation.from_matrix(T[:3, :3]).as_euler("xyz")
        return np.concatenate([T[:3, 3], euler, [1.0 - q[-1] / 100.0]])

    def move(self, action) -> None:
        """Apply one end-effector delta: IK -> clamp -> send."""
        action = np.asarray(action, dtype=float)
        q = self.joints()
        T = self.kinematics.forward_kinematics(q)
        target = np.eye(4)
        target[:3, 3] = T[:3, 3] + action[:3]
        target[:3, :3] = Rotation.from_euler("xyz", action[3:6]).as_matrix() @ T[:3, :3]
        q_new = np.array(self.kinematics.inverse_kinematics(q, target), dtype=float)
        q_new[-1] = q[-1] - action[6] * 100.0  # closedness delta -> percent open
        self.send_joints(q_new)

    def send_joints(self, q) -> None:
        """Send joint targets (``JOINTS`` order), clamped to the calibrated limits."""
        self.follower.send_action({f"{j}.pos": clamp(self.limits, j, float(v)) for j, v in zip(JOINTS, q)})
