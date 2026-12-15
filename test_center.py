"""test_center.py — standalone tests for center.py (Part 3).

Uses the repo contract signatures:
    find_center(contour) -> (cx, cy)
    draw_center(frame, (cx, cy)) -> frame
    CenterSmoother(window_size=5).smooth((cx, cy) or None)

Needs no teammate code: it draws its own shapes, finds their
contours with plain thresholding, and checks find_center against
the known geometric centres.

Run:  python test_center.py
Passes if every check prints OK, test_center_output.png is
written, and the last line is ALL CHECKS PASSED.
"""

import cv2
import numpy as np

from center import CenterSmoother, draw_center, find_center


def main():
    # --- 1. Synthetic shapes: triangle, square, circle (black on white)
    img = np.full((200, 700, 3), 255, dtype=np.uint8)
    cv2.fillPoly(img, [np.array([[100, 50], [50, 150], [150, 150]])], (0, 0, 0))
    cv2.rectangle(img, (300, 50), (400, 150), (0, 0, 0), -1)
    cv2.circle(img, (550, 100), 50, (0, 0, 0), -1)

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY_INV)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    contours = [c for c in contours if cv2.contourArea(c) > 500]
    assert len(contours) == 3, f"expected 3 contours, got {len(contours)}"

    # Known centres: triangle centroid = mean of vertices,
    # square / circle = their drawn centres.
    expected = [(100, 117), (350, 100), (550, 100)]
    got = sorted(find_center(c) for c in contours)
    for (gx, gy), (ex, ey) in zip(got, sorted(expected)):
        assert abs(gx - ex) <= 1 and abs(gy - ey) <= 1, \
            f"centre off: got ({gx}, {gy}), expected ({ex}, {ey})"
    print(f"OK - 3 shapes, centres {got} within 1px of {sorted(expected)}")

    # --- 2. Degenerate contour (m00 == 0) must not crash
    line = np.array([[[0, 0]], [[10, 0]]], dtype=np.int32)
    result = find_center(line)
    assert result == (5, 0), f"fallback wrong: {result}"
    print("OK - m00 == 0 fallback returns bounding-box centre (5, 0)")

    # --- 3. draw_center returns the frame and changes pixels
    before = img.copy()
    returned = draw_center(img, got[0])
    assert returned is img, "draw_center must return the same frame object"
    assert not np.array_equal(before, img), "draw_center changed no pixels"
    for center in got[1:]:
        draw_center(img, center)
    print("OK - draw_center returns frame and changes pixels")

    # --- 4. Smoother averages the last window_size points
    smoother = CenterSmoother(window_size=5)
    out = None
    for point in [(100, 100), (102, 100), (98, 100), (100, 102), (100, 98)]:
        out = smoother.smooth(point)
    assert out == (100, 100), f"smoother average wrong: {out}"
    # 6th point pushes the oldest out of the window of 5:
    # history is now (102,100),(98,100),(100,102),(100,98),(110,110)
    out = smoother.smooth((110, 110))
    assert out == (102, 102), f"smoother window rollover wrong: {out}"
    print("OK - CenterSmoother averages history and rolls its window")

    # --- 5. Smoother None handling
    empty = CenterSmoother()
    assert empty.smooth(None) is None, "smooth(None) on empty history must be None"
    assert empty.window_size == 5 and len(empty.history) == 0
    last = smoother.smooth(None)
    assert last == (102, 102), f"smooth(None) must return last average, got {last}"
    assert len(smoother.history) == 5, "smooth(None) must not add to history"
    print("OK - smooth(None): None on empty history, last average otherwise")

    cv2.imwrite("test_center_output.png", img)
    print("OK - wrote test_center_output.png (centres + crosshairs drawn)")
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
