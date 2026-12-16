"""test_model.py — end-to-end test of the full model.

Draws three known objects on a white background:

    red rectangle   (BGR 0,0,255)     centre (130, 130)
    blue circle     (BGR 255,0,0)     centre (450, 130), radius 60
    green triangle  (BGR 0,255,0)     centroid (700, 153)

then runs preprocess + detect_objects and, for every contour,
checks shape (Part 1), colour (Part 2) and center (Part 3)
against the known values.

Run:  python test_model.py
Passes if the last line is ALL MODEL CHECKS PASSED.
"""

import cv2
import numpy as np

from center import find_center
from colour import detect_colour
from detection import detect_objects, preprocess
from shape import classify_shape


def build_scene():
    img = np.full((300, 900, 3), 255, dtype=np.uint8)
    # Red rectangle: corners (60, 80) to (200, 180) -> 140 x 100.
    cv2.rectangle(img, (60, 80), (200, 180), (0, 0, 255), -1)
    # Blue circle: centre (450, 130), radius 60.
    cv2.circle(img, (450, 130), 60, (255, 0, 0), -1)
    # Green triangle: vertices (700,60), (640,200), (760,200).
    triangle = np.array([[700, 60], [640, 200], [760, 200]])
    cv2.fillPoly(img, [triangle], (0, 255, 0))
    return img


# name, expected shape, expected colour, expected centre
EXPECTED = [
    ("red rectangle", "Rectangle", "Red", (130, 130)),
    ("blue circle", "Circle", "Royal Blue", (450, 130)),
    ("green triangle", "Triangle", "Green", (700, 153)),
]


def main():
    img = build_scene()
    cv2.imwrite("test_model_input.png", img)

    contours = detect_objects(preprocess(img))
    assert len(contours) == len(EXPECTED), \
        f"expected {len(EXPECTED)} contours, got {len(contours)}"
    print(f"OK - detect_objects found exactly {len(contours)} contours")

    results = []
    used = set()
    for contour in contours:
        center = find_center(contour)
        # Match this contour to the nearest known object by centre.
        idx = min(range(len(EXPECTED)),
                  key=lambda i: (center[0] - EXPECTED[i][3][0]) ** 2
                  + (center[1] - EXPECTED[i][3][1]) ** 2)
        assert idx not in used, "two contours matched the same object"
        used.add(idx)

        name, exp_shape, exp_colour, (ex, ey) = EXPECTED[idx]
        shape = classify_shape(contour)
        colour = detect_colour(img, contour)

        assert shape == exp_shape, \
            f"{name}: shape {shape!r}, expected {exp_shape!r}"
        assert colour == exp_colour, \
            f"{name}: colour {colour!r}, expected {exp_colour!r}"
        assert abs(center[0] - ex) <= 3 and abs(center[1] - ey) <= 3, \
            f"{name}: centre {center}, expected within 3px of {(ex, ey)}"
        results.append((name, shape, colour, center, (ex, ey)))

    print()
    print(f"{'object':<16} {'shape':<11} {'colour':<8} "
          f"{'centre':<13} {'expected':<13}")
    print("-" * 61)
    for name, shape, colour, center, expected in sorted(results):
        print(f"{name:<16} {shape:<11} {colour:<8} "
              f"{str(center):<13} {str(expected):<13}")
    print()
    print("ALL MODEL CHECKS PASSED")


if __name__ == "__main__":
    main()
