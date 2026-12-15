"""colour.py — Part 2: Colour distinguishing.

    detect_colour(frame, contour) -> str

Masks the frame down to the contour's interior, converts to HSV,
and summarises the hue / saturation / value inside the mask.
The summary is then mapped to a colour name.

Two choices make the summary survive real camera frames:

- Hue is averaged CIRCULARLY (mean of unit vectors, weighted
  by saturation): red straddles the 0/180 wrap of OpenCV's hue
  scale, so an ordinary mean of a red object can land near 90
  and read as "Blue". The circular mean stays red, and the
  saturation weight keeps near-grey pixels (whose hue is just
  sensor noise) from pulling it around.
- Saturation and value use the MEDIAN, not the mean: a glossy
  highlight, a shadow, or a printed stripe covers only part of
  an object, but it drags a mean a long way; the median stays
  with the object's own colour.

Low-saturation pixels are decided by brightness first (Black /
White / Gray); saturated pixels are decided by hue, with a
brightness check that separates Brown from Orange.

Returns one of: "Red", "Orange", "Yellow", "Green", "Blue",
"Purple", "Pink", "Brown", "Black", "White", "Gray", "Unknown".
"""

import cv2
import numpy as np


def detect_colour(frame: np.ndarray, contour: np.ndarray) -> str:
    """Return the dominant colour name inside *contour*."""
    if frame is None or contour is None or len(contour) == 0:
        return "Unknown"

    # Filled mask of the contour, eroded so edge / background
    # pixels bleeding in at the border don't skew the summary.
    mask = np.zeros(frame.shape[:2], dtype=np.uint8)
    cv2.drawContours(mask, [contour], -1, 255, thickness=cv2.FILLED)
    mask = cv2.erode(mask, np.ones((3, 3), np.uint8), iterations=2)
    if cv2.countNonZero(mask) == 0:
        return "Unknown"

    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    hue_px = hsv[:, :, 0][mask > 0].astype(np.float64)
    sat_px = hsv[:, :, 1][mask > 0].astype(np.float64)
    val_px = hsv[:, :, 2][mask > 0].astype(np.float64)

    # Circular mean of hue, weighted by saturation (OpenCV hue
    # 0-179 covers 0-360 degrees, so the angle is hue * 2).
    # An ordinary mean breaks on red: pixels at hue 2 and hue 178
    # average to 90, which is green/blue territory.
    angles = np.deg2rad(hue_px * 2.0)
    weights = sat_px / 255.0
    w_sum = float(weights.sum())
    if w_sum <= 0:
        hue = 0.0
    else:
        mean_sin = float(np.sum(weights * np.sin(angles)) / w_sum)
        mean_cos = float(np.sum(weights * np.cos(angles)) / w_sum)
        hue = (np.rad2deg(np.arctan2(mean_sin, mean_cos)) / 2.0) % 180.0

    # Medians: a highlight, a shadow or a printed stripe only
    # covers part of the object, so the median stays with the
    # object's own saturation and brightness.
    sat = float(np.median(sat_px))
    val = float(np.median(val_px))

    # --- Achromatic: decide by brightness only -------------------
    # Dark pixels lie: at low brightness the saturation reading
    # inflates (a black plastic bowl measured V ~ 60, S ~ 125 —
    # its weak blue-ish reflection is NOT a blue object), so a
    # dark object is "Black" unless its colour is STRONG (a navy
    # blue in dim light measures S ~ 200 and keeps its hue).
    if val < 35 or (val < 70 and sat < 160):
        return "Black"
    if sat < 40:
        # A white object under indoor light often measures just
        # under 200 (the real charger measured V = 199), while a
        # light grey object measures ~190, so the line sits at 195.
        if val > 195:
            return "White"
        if val < 80:
            return "Black"
        return "Gray"
    # Bright but only weakly coloured is white under a coloured
    # light cast: white paper in a bluish camera feed measured
    # V ~ 248, S ~ 54, hue ~ 104 — without this rule it reads
    # "Blue". The line sits at S 65: below it the colour is too
    # weak to trust, above it a real pale colour (pale pink at
    # S 90, pale blue at S 80) keeps its name. One honest
    # casualty: a very pale lavender (S ~ 60) still reads White
    # — at that saturation it is genuinely hard to tell from
    # white, and moving the line down would start calling beige
    # (also S ~ 60) "Orange" and cast-white "Blue", both worse.
    if val > 200 and sat < 65:
        return "White"

    # --- Brown is dark orange --------------------------------------
    if 8 <= hue < 25 and val < 130:
        return "Brown"

    # --- Chromatic: decide by hue (OpenCV hue scale 0-179) --------
    if hue < 5 or hue >= 170:
        return "Red"
    if hue < 19:
        return "Orange"
    if hue < 34:
        return "Yellow"
    if hue < 86:
        return "Green"
    if hue < 131:
        return "Blue"
    if hue < 156:
        return "Purple"
    return "Pink"
