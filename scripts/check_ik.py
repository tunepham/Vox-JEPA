"""Check kinematics against the real arm, without moving it.

Reads the joints, computes the end-effector pose (FK), solves IK for that same pose and
prints how far the solution is from where the arm actually is.
"""

import pathlib

import numpy as np
import yaml

from voxjepa.robot import JOINTS, Robot

cfg = yaml.safe_load(pathlib.Path("config.yaml").read_text())
robot = Robot(**cfg["robot"])  # no cameras needed
robot.connect()
try:
    q = robot.joints()
    T = robot.kinematics.forward_kinematics(q)
    q_ik = np.asarray(robot.kinematics.inverse_kinematics(q, T))
    print("pose [x y z roll pitch yaw grip]:", np.round(robot.pose(), 4))
    for name, a, b in zip(JOINTS[:-1], q, q_ik):
        print(f"{name:14s} measured {a:8.2f}  ik {b:8.2f}  error {b - a:6.2f} deg")
finally:
    robot.disconnect()
