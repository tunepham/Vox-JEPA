"""Box 3: (text, bbox, frame) -> goal latent."""

import numpy as np
import torch

from voxjepa.detector import BBox


def goal_latent(text: str, bbox: BBox, frame: np.ndarray, world_model) -> torch.Tensor:
    """Latent ``[1, N, D]`` of the scene the command asks for, in the world model's space."""
    raise NotImplementedError
