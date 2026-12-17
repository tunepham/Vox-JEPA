import torch

from fakes import PointRobot, PointWorld
from voxjepa.main import reach

CFG = {
    "cem": {"horizon": 1, "samples": 300, "topk": 10, "steps": 10, "max_delta": 0.05, "momentum": 0.15},
    "thresholds": {"goal_distance": 0.005, "max_steps": 20},
}


def test_reach_drives_the_robot_to_the_goal():
    torch.manual_seed(0)
    robot, goal = PointRobot(), torch.tensor([[[0.12, -0.08, 0.1]]])
    assert reach(robot, PointWorld(), goal, CFG)
    assert abs(robot.position - goal[0, 0].numpy()).mean() < 0.005
    assert 2 <= robot.moves < 20  # further than one step away, well inside the budget


def test_reach_gives_up_after_max_steps():
    torch.manual_seed(0)
    robot = PointRobot()
    cfg = CFG | {"thresholds": {"goal_distance": 0.005, "max_steps": 3}}
    assert not reach(robot, PointWorld(), torch.tensor([[[5.0, 5.0, 5.0]]]), cfg)
    assert robot.moves == 3


def test_reach_does_not_move_when_already_there():
    robot = PointRobot()
    assert reach(robot, PointWorld(), torch.zeros(1, 1, 3), CFG)
    assert robot.moves == 0
