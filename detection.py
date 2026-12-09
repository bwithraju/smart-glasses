"""Shared base module for frame preprocessing and object contour detection.

Owner: shared
"""

from typing import List
import numpy as np


def preprocess(frame: np.ndarray) -> np.ndarray:
    """Preprocess a raw BGR video frame for contour detection.

    TODO: Convert frame to grayscale, apply Gaussian/median blur, and
    threshold/edge-detect to produce a binary image ready for contour extraction.

    Args:
        frame: Input BGR image as a NumPy array (H, W, 3).

    Returns:
        Processed image as a NumPy array (e.g. binary mask or grayscale frame).
    """
    # TODO: Implement grayscale, blur, and threshold preprocessing.
    return frame


def detect_objects(frame: np.ndarray) -> List[np.ndarray]:
    """Detect object contours in a preprocessed frame.

    TODO: Run cv2.findContours on the preprocessed frame and filter out
    noise contours by area/aspect ratio.

    Args:
        frame: Preprocessed image as a NumPy array.

    Returns:
        List of detected contours (each contour is a NumPy array of points).
    """
    # TODO: Implement contour detection and filtering.
    return []
