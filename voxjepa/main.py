"""The control loop: listen -> detect -> goal -> (encode -> plan -> act) until reached."""

import pathlib
import sys

import yaml

from voxjepa import detector, goal, planner, stt
from voxjepa.robot import Robot
from voxjepa.world_model import WorldModel, l1


def reach(robot, world_model, z_goal, cfg) -> bool:
    """Plan and act until the scene latent is within the goal threshold. True if it got there."""
    for _ in range(cfg["thresholds"]["max_steps"]):
        z = world_model.encode(robot.frame())
        if l1(z, z_goal).item() < cfg["thresholds"]["goal_distance"]:
            return True
        action = planner.plan(world_model, z, robot.pose(), z_goal, **cfg["cem"])  # Box 4
        robot.move(action.cpu().numpy())  # Boxes 5-6
    return False


def run(cfg) -> None:
    world_model = WorldModel.load(cfg["world_model"]["device"])
    finder = detector.Detector(**cfg["detector"])
    robot = Robot(**cfg["robot"], cameras=cfg["cameras"])
    robot.connect()
    try:
        while True:
            text = stt.listen(**cfg["stt"])  # Box 1
            nouns = detector.extract_nouns(text)  # Box 2: "pick up the red cup" -> ["red cup"]
            if not nouns:
                continue
            frame = robot.frame()
            found = finder.detect(frame, nouns[0], cfg["thresholds"]["detect_score"], others=nouns[1:])
            if found is None:
                continue
            z_goal = goal.goal_latent(text, found.bbox, frame, world_model)  # Box 3
            reach(robot, world_model, z_goal, cfg)
    finally:
        robot.disconnect()


def main() -> None:
    path = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "config.yaml")
    run(yaml.safe_load(path.read_text()))


if __name__ == "__main__":
    main()
