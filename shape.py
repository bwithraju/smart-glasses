"""Part 1: Shape classification from detected contours."""

import numpy as np


def classify_shape(contour: np.ndarray) -> str:
    """Classify the geometric shape of a contour.

    TODO: Approximate contour polygon with cv2.approxPolyDP and classify as
    Triangle, Square, Rectangle, Circle, or Polygon based on vertex count,
    aspect ratio, and circularity.

    Args:
        contour: Single object contour as a NumPy array of points.

    Returns:
        Shape name string (e.g. "Triangle", "Square", "Rectangle", "Circle", "Polygon").
    """
    # TODO: Implement contour shape classification.
    return "Unknown"
