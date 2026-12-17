import torch

from fakes import PointWorld
from voxjepa.planner import cem, plan


def test_cem_finds_the_minimum_of_a_quadratic():
    target = torch.tensor([[0.3, -0.2], [0.1, 0.4]])
    best = cem(
        lambda a: ((a - target) ** 2).sum(dim=(1, 2)),
        torch.zeros(2, 2),
        torch.ones(2, 2),
        -1.0,
        1.0,
        samples=200,
        topk=20,
        steps=15,
        generator=torch.Generator().manual_seed(0),
    )
    assert torch.allclose(best, target, atol=0.02)


def test_cem_respects_bounds_and_fixed_dimensions():
    target = torch.tensor([[5.0, 5.0]])
    best = cem(
        lambda a: ((a - target) ** 2).sum(dim=(1, 2)),
        torch.zeros(1, 2),
        torch.tensor([[1.0, 0.0]]),
        -1.0,
        1.0,
        samples=100,
        topk=10,
        steps=10,
        generator=torch.Generator().manual_seed(0),
    )
    assert 0.9 < best[0, 0] <= 1.0  # pushed to the bound
    assert best[0, 1] == 0.0  # zero std: never moves


def test_plan_steps_toward_the_goal():
    z, z_goal = torch.zeros(1, 1, 3), torch.tensor([[[0.04, -0.03, 0.0]]])
    action = plan(
        PointWorld(),
        z,
        torch.zeros(7),
        z_goal,
        horizon=1,
        samples=300,
        topk=10,
        steps=10,
        max_delta=0.05,
        generator=torch.Generator().manual_seed(0),
    )
    assert action.shape == (7,)
    assert torch.allclose(action[:3], z_goal[0, 0], atol=0.005)
    assert torch.all(action[3:6] == 0)  # rotation is never planned
