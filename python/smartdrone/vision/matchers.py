"""The three image matchers behind one interface.

Each takes two grayscale uint8 images and returns matched pixel positions (x, y): row i of the
first array corresponds to row i of the second. Matches are raw; nothing here checks that they
agree on one geometry.

XFeat and ALIKED first find keypoints in each image separately, then a small network
(LighterGlue or LightGlue) pairs them up. LoFTR compares the two images directly.
Weights are downloaded on first use and cached by PyTorch.
"""

from collections.abc import Callable

import numpy as np
import torch
from kornia import feature as KF

Matcher = Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]
NAMES = ("xfeat", "aliked", "loftr")
MAX_KEYPOINTS = 4096


def _tensor(gray: np.ndarray, device: str, channels: int = 1) -> torch.Tensor:
    image = torch.from_numpy(gray).to(device).float() / 255
    return image[None, None].repeat(1, channels, 1, 1)


def _sparse(extract, glue, device: str) -> Matcher:
    @torch.inference_mode()
    def match(image0: np.ndarray, image1: np.ndarray):
        data = {}
        for name, image in (("image0", image0), ("image1", image1)):
            keypoints, descriptors = extract(image)
            size = torch.tensor([[image.shape[1], image.shape[0]]], device=device)
            data[name] = {
                "keypoints": keypoints[None],
                "descriptors": descriptors[None],
                "image_size": size,
            }
        pairs = glue(data)["matches"][0]
        points0 = data["image0"]["keypoints"][0][pairs[:, 0]]
        points1 = data["image1"]["keypoints"][0][pairs[:, 1]]
        return points0.cpu().numpy(), points1.cpu().numpy()

    return match


def load(name: str, device: str = "cuda") -> Matcher:
    if name == "xfeat":
        model = KF.XFeat.from_pretrained(top_k=MAX_KEYPOINTS).to(device)
        glue = KF.LightGlue("xfeat").eval().to(device)

        def extract(gray):
            out = model.detectAndCompute(_tensor(gray, device))[0]
            return out["keypoints"], out["descriptors"]

        return _sparse(extract, glue, device)

    if name == "aliked":
        model = KF.ALIKED.from_pretrained("aliked-n16", max_num_keypoints=MAX_KEYPOINTS)
        model = model.eval().to(device)
        glue = KF.LightGlue("aliked").eval().to(device)

        def extract(gray):
            out = model(_tensor(gray, device, channels=3))[0]
            return out.keypoints, out.descriptors

        return _sparse(extract, glue, device)

    if name == "loftr":
        model = KF.LoFTR("outdoor").eval().to(device)

        @torch.inference_mode()
        def match(image0, image1):
            out = model({"image0": _tensor(image0, device), "image1": _tensor(image1, device)})
            return out["keypoints0"].cpu().numpy(), out["keypoints1"].cpu().numpy()

        return match

    raise ValueError(f"unknown matcher {name!r}; choose from {', '.join(NAMES)}")
