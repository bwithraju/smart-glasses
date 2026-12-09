"""Part 3: Object center calculation, visualization, and temporal smoothing."""

from collections import deque
from typing import Optional, Tuple
import numpy as np


def find_center(contour: np.ndarray) -> Tuple[int, int]:
    """Compute the (cx, cy) center of a contour using cv2.moments.

    TODO: Compute moments via cv2.moments(contour). When m00 != 0, return
    (int(m10 / m00), int(m01 / m00)). Provide a fallback (e.g. boundingRect
    center or contour mean) when m00 == 0.

    Args:
        contour: Single object contour as a NumPy array of points.

    Returns:
        Tuple (cx, cy) representing the integer pixel coordinates of the center.
    """
    # TODO: Implement cv2.moments center calculation with m00 == 0 fallback.
    return (0, 0)


def draw_center(frame: np.ndarray, center: Tuple[int, int]) -> np.ndarray:
    """Draw a crosshair and coordinate label at the given center on the frame.

    TODO: Draw a crosshair marker (lines/circle) at (cx, cy) and render a
    coordinate text label "(cx, cy)" nearby using cv2.putText.

    Args:
        frame: Input BGR image as a NumPy array (H, W, 3).
        center: Tuple (cx, cy) center coordinates.

    Returns:
        Annotated BGR frame with crosshair and coordinate label drawn.
    """
    # TODO: Implement crosshair and coordinate label drawing.
    return frame


class CenterSmoother:
    """Smooths center coordinates across recent video frames using a moving average."""

    def __init__(self, window_size: int = 5) -> None:
        """Initialize the smoother with a fixed sliding window size.

        TODO: Store window_size and initialize a deque(maxlen=window_size)
        to hold recent (cx, cy) coordinates.

        Args:
            window_size: Number of recent frames to average over.
        """
        # TODO: Initialize sliding window buffer.
        self.window_size = window_size
        self.history: deque[Tuple[int, int]] = deque(maxlen=window_size)

    def smooth(self, center: Optional[Tuple[int, int]]) -> Optional[Tuple[int, int]]:
        """Update history with a new center and return the averaged (cx, cy) center.

        TODO: Append center to history (if provided) and return the integer
        mean (cx, cy) over the buffered frames.

        Args:
            center: Latest (cx, cy) center coordinates, or None if not detected.

        Returns:
            Smoothed (cx, cy) tuple, or None if history is empty.
        """
        # TODO: Implement moving-average smoothing over recent frames.
        return center
