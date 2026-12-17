import numpy as np
import torch

from voxjepa.world_model import WorldModel, integrate_pose, l1

DIM = 4


class FakeEncoder(torch.nn.Module):
    patch_size = 16

    def forward(self, clip):  # [B, 3, 2, H, W] -> [B, (H/16)*(W/16), DIM]
        patches = torch.nn.functional.avg_pool2d(clip.mean(dim=2), self.patch_size)
        return patches.flatten(2).mean(dim=1)[..., None].expand(-1, -1, DIM)


class FakePredictor(torch.nn.Module):
    """Records its inputs; predicts each frame's tokens shifted by that step's x-action."""

    def __init__(self):
        super().__init__()
        self.calls = []

    def forward(self, z, actions, poses):
        self.calls.append((z.shape, actions.clone(), poses.clone()))
        tokens = z.shape[1] // actions.shape[1]
        return z + actions[:, :, 0].repeat_interleave(tokens, dim=1)[..., None]


def make():
    return WorldModel(FakeEncoder(), FakePredictor(), device="cpu")


def test_encode_gives_one_frame_of_tokens():
    wm = make()
    z = wm.encode(np.random.default_rng(0).integers(0, 255, (480, 640, 3), dtype=np.uint8))
    assert z.shape == (1, wm.tokens_per_frame, DIM) == (1, 256, DIM)


def test_preprocess_resizes_crops_and_normalises():
    x = make().preprocess(np.full((480, 640, 3), 255, np.uint8))
    assert x.shape == (1, 3, 256, 256)
    assert torch.allclose(
        x[0, :, 0, 0], (1 - torch.tensor([0.485, 0.456, 0.406])) / torch.tensor([0.229, 0.224, 0.225])
    )


def test_rollout_feeds_the_predictor_a_growing_context():
    wm = make()
    z = torch.zeros(1, wm.tokens_per_frame, DIM)
    actions = torch.zeros(5, 2, 7)
    actions[:, :, 0] = 0.01
    out = wm.rollout(z, np.array([0.1, 0.2, 0.3, 0, 0, 0, 0.5]), actions)
    assert out.shape == (5, wm.tokens_per_frame, DIM)
    (shape1, a1, p1), (shape2, a2, p2) = wm.predictor.calls
    assert shape1 == (5, 256, DIM) and a1.shape == (5, 1, 7) and p1.shape == (5, 1, 7)
    assert shape2 == (5, 512, DIM) and a2.shape == (5, 2, 7) and p2.shape == (5, 2, 7)
    assert torch.allclose(p2[:, 1, :3], torch.tensor([0.11, 0.2, 0.3]))  # pose advanced by the first action


def test_integrate_pose():
    pose = torch.tensor([[0.1, 0.0, 0.0, 0.0, 0.0, 0.5, 0.9]])
    action = torch.tensor([[0.02, 0.0, -0.01, 0.0, 0.0, 0.25, 0.3]])
    new = integrate_pose(pose, action)
    assert torch.allclose(new, torch.tensor([[0.12, 0.0, -0.01, 0.0, 0.0, 0.75, 1.0]]), atol=1e-6)


def test_l1_is_per_sample():
    a, b = torch.zeros(2, 3, 4), torch.ones(2, 3, 4)
    b[1] *= 2
    assert l1(a, b).tolist() == [1.0, 2.0]
