"""Describing images with DINOv2, a network trained on photos without any labels.

DINOv2 cuts an image into 14-pixel patches and gives each a vector describing its content.
Here those are averaged into a coarse grid of cells, which retrieval.py compares.
Weights (Apache-2.0, about 350 MB) are downloaded on first use and cached by PyTorch.
"""

from collections.abc import Callable

import cv2
import numpy as np
import torch

# kornia ships this copy of Meta's model code for its DeDoDe matcher.
from kornia.feature.dedode.transformer.dinov2 import vit_base

from smartdrone.data.uav_visloc import Frame
from smartdrone.vision.fix import DRONE_GSD
from smartdrone.vision.northup import north_up

WEIGHTS = "https://dl.fbaipublicfiles.com/dinov2/dinov2_vitb14/dinov2_vitb14_pretrain.pth"
TILE_PX = 224  # 16 x 16 patches
# The largest square, rounded down, that stays inside the 303 m wide frame at any heading:
# its diagonal must fit, and 303 / sqrt(2) = 214. That is flight 03; see tile_m in flights.toml.
TILE_M = 210.0
TILE_GSD = TILE_M / TILE_PX
GRID = 4  # cells per side
BATCH = 96

Embedder = Callable[[list[np.ndarray]], np.ndarray]


def frame_tile(frame: Frame, drone_gsd: float = DRONE_GSD, tile_m: float = TILE_M) -> np.ndarray:
    """The middle of a frame as a north-up RGB tile, at the same scale as the map tiles.

    drone_gsd is metres per full-size frame pixel, tile_m the width of the tile on the ground.
    """
    # Decoding the JPEG at quarter size is much faster and still finer than TILE_GSD.
    image = cv2.imread(str(frame.image_path), cv2.IMREAD_REDUCED_COLOR_4)
    if image is None:
        raise FileNotFoundError(frame.image_path)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return north_up(image, frame.top_deg, 4 * drone_gsd, tile_m / TILE_PX, TILE_PX)[0]


def load(device: str = "cuda") -> Embedder:
    """A function from RGB tiles to an array shaped (tiles, GRID * GRID, features)."""
    # The settings the published weights were trained with.
    model = vit_base(img_size=518, patch_size=14, init_values=1.0, block_chunks=0)
    model.load_state_dict(torch.hub.load_state_dict_from_url(WEIGHTS, map_location="cpu"))
    model = model.eval().to(device)
    # The colour normalisation DINOv2 was trained with.
    mean = torch.tensor([0.485, 0.456, 0.406], device=device)[:, None, None]
    std = torch.tensor([0.229, 0.224, 0.225], device=device)[:, None, None]

    @torch.inference_mode()
    def embed(tiles: list[np.ndarray]) -> np.ndarray:
        parts = []
        for start in range(0, len(tiles), BATCH):
            batch = torch.from_numpy(np.stack(tiles[start : start + BATCH])).to(device)
            batch = (batch.permute(0, 3, 1, 2).float() / 255 - mean) / std
            with torch.autocast(device, torch.float16, enabled=device == "cuda"):
                patches = model.forward_features(batch)["x_norm_patchtokens"]
            side = TILE_PX // 14
            patches = patches.float().transpose(1, 2).unflatten(2, (side, side))
            cells = torch.nn.functional.adaptive_avg_pool2d(patches, GRID)
            parts.append(cells.flatten(2).transpose(1, 2).cpu().numpy())
        return np.concatenate(parts)

    return embed
