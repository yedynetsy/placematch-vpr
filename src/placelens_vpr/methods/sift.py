"""Extract SIFT keypoints and gradient descriptors from RGB images."""

import cv2
import numpy as np
from numpy.typing import NDArray


def extract_sift(
    image_rgb: NDArray[np.uint8],
) -> tuple[tuple[cv2.KeyPoint, ...], NDArray[np.float32]]:
    """Return keypoints and one 128-element descriptor per keypoint."""
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    sift = cv2.SIFT_create()
    keypoints, descriptors = sift.detectAndCompute(gray, None)
    if descriptors is None:
        descriptors = np.empty((0, 128), dtype=np.float32)
    return tuple(keypoints), descriptors
