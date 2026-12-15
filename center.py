"""center.py — Part 3: Center determination.

Finds the center (centroid) of a detected object from its contour,
draws a marker at that center on a frame, and provides a smoother
that averages recent centers so the marker does not jitter on video.

Contract (matches the smart-glasses repo stub on main):
    find_center(contour) -> (cx, cy)
    draw_center(frame, center) -> frame
    CenterSmoother(window_size=5).smooth(center) -> (cx, cy) or None

This module only needs a contour — it does not depend on the shape
(Part 1) or colour (Part 2) results.
"""

from collections import deque
from typing import Optional, Tuple

import cv2
import numpy as np


# ---------------------------------------------------------------------------
# Core: center determination
# ---------------------------------------------------------------------------

def find_center(contour: np.ndarray) -> Tuple[int, int]:
    """Return the center (centroid) of a contour as (cx, cy).

    Uses image moments: cx = int(m10 / m00), cy = int(m01 / m00).
    When m00 == 0 (a degenerate / line-like contour with no area),
    falls back to the center of the contour's bounding rectangle
    instead of dividing by zero.

    The moments centroid of a non-convex contour (a C-shape, a
    crescent, a ring) can land OUTSIDE the object itself, in the
    notch or the hole. If the centroid is outside the contour
    (pointPolygonTest < 0), fall back to the bounding-rect centre
    as well, so the marker always lands on/near the object.
    """
    moments = cv2.moments(contour)
    m00 = moments["m00"]
    if m00 == 0:
        x, y, w, h = cv2.boundingRect(contour)
        return (x + w // 2, y + h // 2)
    cx = int(moments["m10"] / m00)
    cy = int(moments["m01"] / m00)
    if cv2.pointPolygonTest(contour, (float(cx), float(cy)),
                            False) < 0:
        x, y, w, h = cv2.boundingRect(contour)
        return (x + w // 2, y + h // 2)
    return (cx, cy)


# ---------------------------------------------------------------------------
# Carve-out: drawing + smoothing
# ---------------------------------------------------------------------------

def draw_center(frame: np.ndarray, center: Tuple[int, int]) -> np.ndarray:
    """Draw a center marker on *frame* at *center* and return the frame.

    Draws a filled circle, a crosshair, and the "(cx, cy)" coordinate
    label next to the marker.
    """
    cx, cy = center
    color = (0, 0, 255)
    cv2.circle(frame, (cx, cy), 5, color, -1)
    cv2.line(frame, (cx - 12, cy), (cx + 12, cy), color, 2)
    cv2.line(frame, (cx, cy - 12), (cx, cy + 12), color, 2)
    cv2.putText(frame, f"({cx}, {cy})", (cx + 10, cy - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
    return frame


class CenterSmoother:
    """Smooth center points by averaging the most recent ones.

    Keeps a history of up to *window_size* centers. Each call to
    smooth() appends the new center (if one was given) and returns
    the integer mean over the history, which steadies the marker
    when the detected contour jitters from frame to frame.
    """

    def __init__(self, window_size: int = 5):
        self.window_size = window_size
        self.history = deque(maxlen=window_size)

    def smooth(self, center: Optional[Tuple[int, int]]) -> Optional[Tuple[int, int]]:
        """Add *center* to the history and return the averaged center.

        If *center* is None, nothing is added: the last average is
        returned if the history is non-empty, otherwise None.
        """
        if center is not None:
            self.history.append(center)
        if not self.history:
            return None
        n = len(self.history)
        cx = sum(point[0] for point in self.history) // n
        cy = sum(point[1] for point in self.history) // n
        return (cx, cy)
