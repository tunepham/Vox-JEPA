"""Stand-ins for the arm and the world model, so tests need no hardware or weights."""

import numpy as np
import torch

from voxjepa.robot import JOINTS

MM = 0.001  # FakeKinematics: one degree on a joint moves the end effector 1 mm along one axis


class FakeFollower:
    def __init__(self, joints=None):
        self.q = dict(zip(JOINTS, joints if joints is not None else [0, 0, 0, 0, 0, 50]))
        self.sent = []

    def get_observation(self):
        return {f"{j}.pos": v for j, v in self.q.items()} | {"front": np.zeros((4, 4, 3), np.uint8)}

    def send_action(self, action):
        self.sent.append(action)
        self.q = {k.removesuffix(".pos"): v for k, v in action.items()}


class FakeKinematics:
    """The first three joints translate the end effector along x, y, z."""

    def forward_kinematics(self, q):
        T = np.eye(4)
        T[:3, 3] = np.asarray(q[:3]) * MM
        return T

    def inverse_kinematics(self, q, target):
        out = np.array(q, dtype=float)
        out[:3] = target[:3, 3] / MM
        return out


class PointWorld:
    """A world whose latent is the end-effector position; actions add to it."""

    def encode(self, frame):
        return torch.as_tensor(frame, dtype=torch.float32).view(1, 1, 3)

    def rollout(self, z, pose, actions):
        return z + actions[:, :, :3].sum(dim=1)[:, None, :]


class PointRobot:
    def __init__(self):
        self.position = np.zeros(3)
        self.moves = 0

    def frame(self):
        return self.position.copy()

    def pose(self):
        return np.concatenate([self.position, np.zeros(4)])

    def move(self, action):
        self.position = self.position + np.asarray(action[:3], dtype=float)
        self.moves += 1
