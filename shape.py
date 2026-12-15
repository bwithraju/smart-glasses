"""shape.py — Part 1: Shape classification.

    classify_shape(contour) -> str

Classifies one contour by approximating its outline to a polygon
(cv2.approxPolyDP) and combining three cues:

- vertex count of the approximation (3 = triangle, 4 = quad, ...)
- aspect ratio of the bounding rectangle (square vs rectangle)
- circularity 4*pi*area / perimeter^2 (1.0 = perfect circle)

Returns one of: "Triangle", "Square", "Rectangle", "Circle",
"Polygon", "Unknown".
"""

import cv2
import numpy as np


def classify_shape(contour: np.ndarray) -> str:
    """Return the shape name for *contour*."""
    area = cv2.contourArea(contour)
    perimeter = cv2.arcLength(contour, True)
    if area <= 0 or perimeter <= 0:
        return "Unknown"

    approx = cv2.approxPolyDP(contour, 0.02 * perimeter, True)
    vertices = len(approx)

    if vertices == 3:
        return "Triangle"

    if vertices == 4:
        # Use the ROTATED rectangle's side lengths, not the
        # axis-aligned bounding box: a square photographed at an
        # angle still has equal minAreaRect sides, while its
        # axis-aligned box can look stretched (and a rotated
        # rectangle's box can look square).
        (_, _), (rw, rh), _ = cv2.minAreaRect(contour)
        if rw <= 0 or rh <= 0:
            return "Unknown"
        aspect = max(rw, rh) / float(min(rw, rh))
        # Near 1:1 -> square, clearly stretched -> rectangle.
        return "Square" if aspect <= 1.05 else "Rectangle"

    # A ROUNDED rectangle is not a circle, even though it looks
    # like one to the tests below: with a big corner radius its
    # outline approximates to 7-8 vertices and its circularity
    # passes 0.80. Two facts together give it away — it fills
    # much more of its bounding box than a circle ever does (a
    # circle fills pi/4 = 0.785; a rounded rectangle fills 0.83
    # or more, because only its corners are cut off), AND at a
    # coarser approximation (5% of the perimeter) it collapses
    # to exactly 4 vertices, its four corners. A real circle
    # fails the first test (extent 0.77-0.78); a circle cut in
    # half by the touching-object split fails the second (its
    # coarse approximation has 5 vertices: the arc plus the
    # straight cut). So both tests together only fire on a
    # rounded rectangle, which is then a quad: Square vs
    # Rectangle by its rotated sides, exactly as above.
    _, _, bw, bh = cv2.boundingRect(contour)
    coarse = cv2.approxPolyDP(contour, 0.05 * perimeter, True)
    if (bw > 0 and bh > 0 and area / (bw * bh) > 0.82
            and len(coarse) == 4):
        (_, _), (rw, rh), _ = cv2.minAreaRect(contour)
        if rw > 0 and rh > 0:
            aspect = max(rw, rh) / float(min(rw, rh))
            return "Square" if aspect <= 1.05 else "Rectangle"

    # 5+ vertices: a circle approximates to many vertices but keeps
    # a circularity close to 1; anything else is a generic polygon.
    circularity = 4 * np.pi * area / (perimeter * perimeter)
    if circularity > 0.80:
        return "Circle"

    # A circle seen at an angle becomes an ellipse: if the fitted
    # ellipse is nearly round (minor/major >= 0.75) and the contour
    # is still fairly circular, call it a circle.
    if len(contour) >= 5:
        try:
            (_, _), (axis_a, axis_b), _ = cv2.fitEllipse(contour)
        except cv2.error:
            axis_a = axis_b = 0.0
        if axis_a > 0 and axis_b > 0:
            ratio = min(axis_a, axis_b) / float(max(axis_a, axis_b))
            if ratio >= 0.75 and circularity >= 0.65:
                return "Circle"

    if vertices >= 5:
        return "Polygon"

    return "Unknown"
