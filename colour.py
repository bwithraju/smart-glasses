"""Part 2: Colour detection inside detected contours."""

import numpy as np


def detect_colour(frame: np.ndarray, contour: np.ndarray) -> str:
    """Detect the dominant colour inside a contour using HSV mean values.

    TODO: Create a binary mask for the contour, convert the frame to HSV,
    compute the mean HSV values inside the mask, and map to a colour name.

    Args:
        frame: Input BGR image as a NumPy array (H, W, 3).
        contour: Single object contour as a NumPy array of points.

    Returns:
        Detected colour name string (e.g. "Red", "Blue", "Green").
    """
    # TODO: Implement HSV mask mean colour classification.
    return "Unknown"
