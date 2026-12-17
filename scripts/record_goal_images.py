"""Save the current camera view as a goal image: python scripts/record_goal_images.py <name>

Writes data/goals/<name>.png (data/ is git-ignored).
"""

import pathlib
import sys

import cv2
import yaml

from voxjepa.robot import Robot

name = sys.argv[1]
cfg = yaml.safe_load(pathlib.Path("config.yaml").read_text())
robot = Robot(**cfg["robot"], cameras=cfg["cameras"])
robot.connect()
try:
    frame = robot.frame()
finally:
    robot.disconnect()

out = pathlib.Path("data/goals") / f"{name}.png"
out.parent.mkdir(parents=True, exist_ok=True)
cv2.imwrite(str(out), cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
print("saved", out, frame.shape)
