"""Finding frames that appear in both the original and the extended UAV-VisLoc set.

A frame used for calibration must not come back in the test under another name. Files cannot
be compared byte by byte, because the extended set crops, turns and compresses its images
again. So two things are compared: where the frame was taken, and what it shows.

This uses true positions and is for preparing data only, never for navigation.
"""

import cv2
import numpy as np
import pandas as pd

from smartdrone.geo.frames import LocalFrame

RINGS, ANGLES, WAVES = 32, 256, 16
SAME_PLACE_M = 1.0
# Of 512. Set on flight 03 with copies turned, cropped and compressed the way the extended set
# describes: true pairs differed in at most 56 bits, different frames in at least 66.
SAME_IMAGE_BITS = 60


def image_hash(image: np.ndarray, turned_crop: bool) -> np.ndarray:
    """512 bits describing the middle of a grayscale image, whichever way up it is.

    The middle is a disc, unrolled into rings by angle. Turning the image only slides each ring
    along, which leaves the strengths of its Fourier waves alone, so those are what is kept.
    turned_crop is True for the extended set, whose images are the square that just fits
    inside that same disc's surroundings: 1 / sqrt(2) of the camera frame's height.
    """
    height, width = image.shape
    radius = min(height, width) / 2 / (1 if turned_crop else np.sqrt(2))
    # Shrink first, so that every ring sample is an average over ground, not single pixels.
    scale = RINGS * 2 / radius
    small = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    centre = (small.shape[1] / 2 - 0.5, small.shape[0] / 2 - 0.5)
    rings = cv2.warpPolar(
        small.astype(np.float32), (RINGS, ANGLES), centre, RINGS * 2, cv2.INTER_LINEAR
    )
    waves = np.abs(np.fft.rfft(rings, axis=0))[1 : WAVES + 1]
    # Compared with the typical strength of the same wave, so contrast does not matter.
    return np.packbits(waves > np.median(waves, axis=1, keepdims=True))


def shared_frames(
    a: pd.DataFrame,
    b: pd.DataFrame,
    hashes_a: np.ndarray | None = None,
    hashes_b: np.ndarray | None = None,
) -> pd.DataFrame:
    """Frames of a that also seem to be in b, one row each.

    a and b need columns filename, lat and lon; hashes are stacked `image_hash` results in the
    same order. `found_by` is "both", "position" or "image". The last two deserve a look: one
    set's position may have been corrected, or the drone may have photographed one spot twice.
    """
    local = LocalFrame(a.lat.mean(), a.lon.mean())
    here = np.c_[local.to_en(a.lat.to_numpy(), a.lon.to_numpy())]
    there = np.c_[local.to_en(b.lat.to_numpy(), b.lon.to_numpy())]
    use_images = hashes_a is not None and hashes_b is not None
    rows = []
    for i, point in enumerate(here):
        metres = np.linalg.norm(there - point, axis=1)
        near = int(metres.argmin())
        row = {"file_a": a.filename.iloc[i], "file_b": b.filename.iloc[near]}
        placed = metres[near] <= SAME_PLACE_M
        looks = False
        if use_images:
            bits = np.bitwise_count(hashes_b ^ hashes_a[i]).sum(axis=1)
            alike = near if placed and bits[near] <= SAME_IMAGE_BITS else int(bits.argmin())
            looks = bits[alike] <= SAME_IMAGE_BITS
            if looks and alike != near:
                row["file_b"], near = b.filename.iloc[alike], alike
                placed = metres[near] <= SAME_PLACE_M
            row["bits"] = int(bits[near])
        if placed or looks:
            row["metres"] = float(metres[near])
            row["found_by"] = "both" if placed and looks else "position" if placed else "image"
            rows.append(row)
    return pd.DataFrame(rows, columns=["file_a", "file_b", "metres", "bits", "found_by"])
