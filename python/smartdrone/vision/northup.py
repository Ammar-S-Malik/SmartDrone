"""Rotating and rescaling a downward camera frame so it can be compared with the map."""

import cv2
import numpy as np


def north_up(
    image: np.ndarray, heading_deg: float, image_gsd: float, out_gsd: float, out_px: int
) -> tuple[np.ndarray, np.ndarray]:
    """Return (north-up image, mask of valid pixels), centred on the input's centre.

    heading_deg is the compass bearing the top of the frame points to (clockwise from
    north), so the frame has to be turned clockwise by that much to put north at the top.
    image_gsd and out_gsd are metres per pixel before and after.
    """
    scale = image_gsd / out_gsd
    height, width = image.shape[:2]
    # Shrink by averaging first to avoid aliasing, then rotate.
    if scale < 1:
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        sx, sy = image.shape[1] / width, image.shape[0] / height
        height, width = image.shape[:2]
        scale = scale / ((sx + sy) / 2)
    centre = ((width - 1) / 2, (height - 1) / 2)
    # OpenCV's positive angle is counter-clockwise, hence the minus sign.
    matrix = cv2.getRotationMatrix2D(centre, -heading_deg, scale)
    matrix[0, 2] += (out_px - 1) / 2 - centre[0]
    matrix[1, 2] += (out_px - 1) / 2 - centre[1]
    size = (out_px, out_px)
    warped = cv2.warpAffine(image, matrix, size, flags=cv2.INTER_LINEAR)
    mask = cv2.warpAffine(
        np.full((height, width), 255, np.uint8), matrix, size, flags=cv2.INTER_NEAREST
    )
    return warped, mask
