"""Box 4: cross-entropy method (CEM) over action sequences.

Samples end-effector delta sequences, scores each by how close the world model predicts it
lands to the goal latent, and refits the sampling distribution to the best ones.
Rotation deltas are held at zero, as in the V-JEPA 2-AC reference planner.
"""

import torch

from voxjepa.world_model import l1

ACTION_DIM = 7
GRIPPER_BOUND = 0.75  # largest gripper change per step, as in the reference planner
GRIPPER_DEADBAND = 0.25  # smaller planned gripper changes are dropped, as in the reference planner


def cem(cost_fn, mean, std, lo, hi, *, samples, topk, steps, momentum=0.15, generator=None):
    """Minimise ``cost_fn`` over action sequences.

    ``cost_fn`` maps ``[samples, H, A]`` to ``[samples]`` costs. ``mean``/``std`` are the initial
    ``[H, A]`` sampling distribution; ``lo``/``hi`` (broadcastable to it) bound every sample.
    Dimensions with zero std stay fixed. Returns the final mean ``[H, A]``.
    """
    mean, std = mean.clone(), std.clone()
    for _ in range(steps):
        noise = torch.randn((samples, *mean.shape), generator=generator, device=mean.device, dtype=mean.dtype)
        candidates = torch.clamp(mean + std * noise, min=lo, max=hi)
        elite = candidates[cost_fn(candidates).topk(topk, largest=False).indices]
        mean = momentum * mean + (1 - momentum) * elite.mean(dim=0)
        std = momentum * std + (1 - momentum) * elite.std(dim=0)
    return mean


def plan(
    world_model, z, pose, z_goal, *, horizon, samples, topk, steps, max_delta, momentum=0.15, generator=None
):
    """Return the next action ``[7]`` toward ``z_goal`` from latent ``z`` and end-effector ``pose``."""
    device, dtype = z.device, z.dtype
    mean = torch.zeros(horizon, ACTION_DIM, device=device, dtype=dtype)
    bound = torch.tensor([max_delta] * 3 + [0.0] * 3 + [GRIPPER_BOUND], device=device, dtype=dtype)
    std = torch.tensor([max_delta] * 3 + [0.0] * 3 + [1.0], device=device, dtype=dtype).expand(horizon, -1)

    def cost(actions):
        return l1(world_model.rollout(z, pose, actions), z_goal)

    best = cem(
        cost,
        mean,
        std,
        -bound,
        bound,
        samples=samples,
        topk=topk,
        steps=steps,
        momentum=momentum,
        generator=generator,
    )
    action = best[0].clone()
    if action[-1].abs() < GRIPPER_DEADBAND:
        action[-1] = 0.0
    return action
