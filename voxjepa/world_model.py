"""V-JEPA 2 encoder + action-conditioned predictor: load(), encode(), rollout().

Follows the reference planning code in facebookresearch/vjepa2
(notebooks/utils/world_model_wrapper.py and mpc_utils.py).
"""

import numpy as np
import torch
import torch.nn.functional as F
from scipy.spatial.transform import Rotation

HUB_REPO = "facebookresearch/vjepa2"
HUB_MODEL = "vjepa2_ac_vit_giant"
CROP_SIZE = 256
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def l1(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Mean absolute difference between latents, per batch element."""
    return (a - b).abs().flatten(1).mean(dim=-1)


def integrate_pose(pose: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
    """Pose after applying a delta action. Both ``[S, 7]``; see ``voxjepa.robot`` for the layout."""
    p, a = pose.detach().cpu().numpy(), action.detach().cpu().numpy()
    rot = Rotation.from_euler("xyz", a[:, 3:6]) * Rotation.from_euler("xyz", p[:, 3:6])
    new = np.concatenate(
        [p[:, :3] + a[:, :3], rot.as_euler("xyz"), np.clip(p[:, 6:] + a[:, 6:], 0, 1)], axis=-1
    )
    return torch.from_numpy(new).to(pose.device, pose.dtype)


class WorldModel:
    def __init__(self, encoder, predictor, device: str = "cuda", crop_size: int = CROP_SIZE):
        self.encoder = encoder.to(device).eval()
        self.predictor = predictor.to(device).eval()
        self.device = device
        self.crop_size = crop_size
        self.tokens_per_frame = (crop_size // encoder.patch_size) ** 2

    @classmethod
    def load(cls, device: str = "cuda") -> "WorldModel":
        """Download (first run) and load the pretrained V-JEPA 2-AC ViT-g weights."""
        encoder, predictor = torch.hub.load(HUB_REPO, HUB_MODEL)
        return cls(encoder, predictor, device=device)

    def preprocess(self, frame: np.ndarray) -> torch.Tensor:
        """RGB ``(H, W, 3)`` uint8 -> normalised ``[1, 3, crop, crop]`` on the model device."""
        x = torch.from_numpy(np.ascontiguousarray(frame)).to(self.device).permute(2, 0, 1)[None].float() / 255
        scale = self.crop_size / min(x.shape[-2:])
        size = (
            max(self.crop_size, round(x.shape[-2] * scale)),
            max(self.crop_size, round(x.shape[-1] * scale)),
        )
        x = F.interpolate(x, size=size, mode="bilinear", antialias=True, align_corners=False)
        top, left = (size[0] - self.crop_size) // 2, (size[1] - self.crop_size) // 2
        x = x[..., top : top + self.crop_size, left : left + self.crop_size]
        mean = torch.tensor(MEAN, device=self.device).view(1, 3, 1, 1)
        std = torch.tensor(STD, device=self.device).view(1, 3, 1, 1)
        return (x - mean) / std

    @torch.no_grad()
    def encode(self, frame: np.ndarray) -> torch.Tensor:
        """One frame -> latent ``[1, tokens_per_frame, D]``."""
        clip = self.preprocess(frame).unsqueeze(2).repeat(1, 1, 2, 1, 1)  # [1, C, T=2, H, W]: one tubelet
        z = self.encoder(clip)
        return F.layer_norm(z, (z.size(-1),))

    @torch.no_grad()
    def rollout(self, z: torch.Tensor, pose, actions: torch.Tensor) -> torch.Tensor:
        """Predict the latent after each of ``S`` action sequences.

        ``z``: ``[1, N, D]`` current latent. ``pose``: ``[7]`` current end-effector pose.
        ``actions``: ``[S, H, 7]``. Returns the final latents ``[S, N, D]``.
        """
        samples, horizon, _ = actions.shape
        actions = actions.to(self.device, z.dtype)
        zs = z.expand(samples, -1, -1)  # grows to [S, t*N, D]
        poses = torch.as_tensor(pose, device=self.device, dtype=z.dtype).expand(samples, 1, -1)  # [S, t, 7]
        for t in range(horizon):
            nxt = self.predictor(zs, actions[:, : t + 1], poses)[:, -self.tokens_per_frame :]
            nxt = F.layer_norm(nxt, (nxt.size(-1),))
            zs = torch.cat([zs, nxt], dim=1)
            poses = torch.cat([poses, integrate_pose(poses[:, -1], actions[:, t])[:, None]], dim=1)
        return zs[:, -self.tokens_per_frame :]
