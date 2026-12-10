"""detection.py — Shared base: object detection.

Turns a camera frame into a list of object contours that the rest
of the model works on:

    preprocess(frame) -> binary image
    detect_objects(binary) -> [contour, contour, ...]

main.py calls them in that order — detect_objects() receives the
PREPROCESSED (binary) image, not the raw frame.

Nothing about any specific object is hard-coded: no shape, colour,
size or position is assumed. The model works on whatever a live
camera frame contains. preprocess() separates foreground from
background by three adaptive cues — darkness (Otsu threshold,
which adapts to the lighting of the current frame), colour
saturation (coloured objects stand out from a dull background
even when they are bright, e.g. yellow on white), and outlines
(Canny edges: a bright object on a darker surface, like white
paper on a wooden desk, is invisible to the first two cues but
still has a clear boundary). Like any classical detector it
still needs the object to differ from what is behind it; a busy,
cluttered background will produce extra contours.
"""

from typing import List

import cv2
import numpy as np

# A contour must cover at least this fraction of the whole frame
# to count as an object — a relative limit, so background clutter
# and specks are rejected at any camera resolution. (An absolute
# floor of 500 px applies as well.)
MIN_AREA_FRACTION = 0.003

# A contour covering more than this fraction of the frame is not
# an object, it IS the background / the whole scene (e.g. a uniform
# coloured frame) — reject it instead of marking its middle.
MAX_AREA_FRACTION = 0.70

# Saturation above this (0-255) counts as "coloured foreground",
# whatever its brightness — this is what catches bright objects.
SAT_THRESHOLD = 90


def _fill_solid_loops(contours, out, min_area, max_area):
    """Fill the contours that look like one solid object.

    A real demo object (paper shape, coloured block, ...) is a
    solid loop: its area almost equals the area of its own convex
    hull (solidity >= 0.85) and it fills a good part of its
    bounding box (extent >= 0.40; a triangle is exactly 0.50).
    Background sprawl and edge squiggles fail both tests — on a
    real desk frame the merged background blob had solidity 0.65
    and the frame outlines 0.06, while every real object measured
    0.92 or more.
    """
    for contour in contours:
        area = cv2.contourArea(contour)
        if not (min_area <= area <= max_area):
            continue
        _, _, w, h = cv2.boundingRect(contour)
        if w == 0 or h == 0 or area < 0.40 * w * h:
            continue
        hull_area = cv2.contourArea(cv2.convexHull(contour))
        if hull_area == 0 or area < 0.85 * hull_area:
            continue
        cv2.drawContours(out, [contour], -1, 255, thickness=cv2.FILLED)


def preprocess(frame: np.ndarray) -> np.ndarray:
    """Convert *frame* to a binary image ready for contour finding.

    Candidate foreground comes from three cues:

    - darkness: grayscale + Gaussian blur + Otsu inverse
      threshold (Otsu picks the level from the frame itself, so
      it adapts to live lighting);
    - saturation: the S channel of the HSV frame, thresholded
      (coloured objects stand out even when bright);
    - outlines: Canny edges — a bright object on a darker
      surface (white paper on a wooden desk) is invisible to the
      first two cues, and worse, the inverted Otsu mask turns
      the desk itself into one huge foreground blob that swallows
      the paper. The paper still has a clear outline, though.

    Raw cue masks are NOT used directly: from each cue only the
    contours that form a solid, object-sized loop are filled
    into the result (see _fill_solid_loops), which is what keeps
    background sprawl out. A morphological opening then removes
    specks and a closing joins fragments of one object that
    highlights or print split apart.
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    _, dark_mask = cv2.threshold(blurred, 0, 255,
                                 cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    sat = cv2.GaussianBlur(hsv[:, :, 1], (5, 5), 0)
    _, sat_mask = cv2.threshold(sat, SAT_THRESHOLD, 255,
                                cv2.THRESH_BINARY)
    region_mask = cv2.bitwise_or(dark_mask, sat_mask)

    edges = cv2.Canny(blurred, 50, 150)
    edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=1)

    frame_area = gray.shape[0] * gray.shape[1]
    min_area = max(500, MIN_AREA_FRACTION * frame_area)
    max_area = MAX_AREA_FRACTION * frame_area

    binary = np.zeros(gray.shape, dtype=np.uint8)
    region_contours, _ = cv2.findContours(
        region_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    _fill_solid_loops(region_contours, binary, min_area, max_area)
    edge_contours, _ = cv2.findContours(
        edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    _fill_solid_loops(edge_contours, binary, min_area, max_area)

    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN,
                              np.ones((3, 3), np.uint8))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE,
                              np.ones((5, 5), np.uint8), iterations=2)

    # --- Circle channel ------------------------------------------------
    # A round 3D object (a bowl, a lid, a bottle cap seen from
    # above) defeats all three cues above: shading and highlights
    # break its outline into arcs, so no solid loop forms, and its
    # colour region merges with the desk's. A Hough circle
    # transform looks for exactly the one thing it still has — a
    # round boundary — so any circle it finds (with a strict
    # accumulator threshold, to avoid inventing circles) is added
    # to the mask and flows through the normal pipeline: shape
    # calls it Circle, colour reads its interior, center marks it.
    # It is added AFTER the morphology, and a thin black ring is
    # first drawn on its boundary to cut any bridge to a
    # neighbouring object it touches or overlaps in the image —
    # otherwise the two merge into one contour again.
    min_dim = min(gray.shape[:2])
    circles = cv2.HoughCircles(
        cv2.GaussianBlur(gray, (9, 9), 0), cv2.HOUGH_GRADIENT,
        dp=1.2, minDist=int(0.3 * min_dim), param1=150, param2=80,
        minRadius=int(0.08 * min_dim), maxRadius=int(0.45 * min_dim))
    if circles is not None:
        for x, y, r in np.round(circles[0]).astype(int):
            cv2.circle(binary, (x, y), r, 0, thickness=6)
            cv2.circle(binary, (x, y), max(r - 3, 1), 255,
                       thickness=cv2.FILLED)
    return binary


def _bbox(contour):
    return cv2.boundingRect(contour)


def _bbox_center(box):
    x, y, w, h = box
    return (x + w // 2, y + h // 2)


def _is_duplicate(box, kept_boxes):
    """True if *box* is really the same object as one already kept.

    Two tests, either is enough: the bounding boxes overlap by
    more than 30% of the smaller box, or the two centers are
    closer than half the smaller box's diagonal (fragments of one
    object sit close together; two real objects in a demo do not).
    """
    cx, cy = _bbox_center(box)
    area = box[2] * box[3]
    for other in kept_boxes:
        ox, oy, ow, oh = other
        overlap_w = max(0, min(box[0] + box[2], ox + ow) - max(box[0], ox))
        overlap_h = max(0, min(box[1] + box[3], oy + oh) - max(box[1], oy))
        overlap = overlap_w * overlap_h
        if overlap > 0.30 * min(area, ow * oh):
            return True
        ocx, ocy = _bbox_center(other)
        dist = ((cx - ocx) ** 2 + (cy - ocy) ** 2) ** 0.5
        min_diag = min((box[2] ** 2 + box[3] ** 2) ** 0.5,
                       (ow ** 2 + oh ** 2) ** 0.5)
        if dist < 0.5 * min_diag:
            return True
    return False


def _split_blob(contour, min_area):
    """Split one blob into parts if it is really 2+ objects touching.

    Two overlapping circles produce ONE external contour whose
    distance transform has TWO peaks (one near each circle's
    centre, where the blob is thickest), joined by a lower
    "saddle" at the neck. So: find the distance transform's local
    maxima; if there are at least two strong, well-separated
    peaks, assign every blob pixel to its nearest peak and take
    each part's contour. A single ordinary object (circle, square,
    triangle, rectangle) has exactly one peak / one connected
    peak ridge and is returned unchanged.
    """
    x, y, w, h = cv2.boundingRect(contour)
    if w == 0 or h == 0:
        return [contour]
    mask = np.zeros((h, w), dtype=np.uint8)
    shifted = contour - np.array([[[x, y]]], dtype=contour.dtype)
    cv2.drawContours(mask, [shifted], -1, 255, thickness=cv2.FILLED)

    dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    dmax = float(dist.max())
    if dmax < 12:
        return [contour]

    dilated = cv2.dilate(dist, np.ones((21, 21), np.uint8))
    peak_mask = ((dist + 1e-3 >= dilated)
                 & (dist >= 0.5 * dmax)).astype(np.uint8)
    n, labels = cv2.connectedComponents(peak_mask)
    peaks = []  # (peak distance value, (px, py)) in local coords
    for i in range(1, n):
        comp = labels == i
        if not comp.any():
            continue
        py, px = np.unravel_index(np.argmax(np.where(comp, dist, 0)),
                                  dist.shape)
        peaks.append((float(dist[py, px]), (int(px), int(py))))
    # Strongest first; drop peaks too close to an already-kept one.
    peaks.sort(key=lambda p: -p[0])
    kept = []
    for value, point in peaks:
        if all((point[0] - q[1][0]) ** 2
               + (point[1] - q[1][1]) ** 2 >= 30 ** 2 for q in kept):
            kept.append((value, point))
        if len(kept) == 4:
            break
    if len(kept) < 2:
        return [contour]

    # Assign every blob pixel to its nearest peak.
    ys, xs = np.nonzero(mask)
    d2 = np.stack([(xs - px) ** 2 + (ys - py) ** 2
                   for _, (px, py) in kept]).astype(np.float32)
    nearest = np.argmin(d2, axis=0)

    parts = []
    for k in range(len(kept)):
        sub = np.zeros((h, w), dtype=np.uint8)
        sel = nearest == k
        if not sel.any():
            continue
        sub[ys[sel], xs[sel]] = 255
        sub_contours, _ = cv2.findContours(
            sub, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not sub_contours:
            continue
        biggest = max(sub_contours, key=cv2.contourArea)
        if cv2.contourArea(biggest) >= min_area:
            parts.append(biggest + np.array([[[x, y]]],
                                             dtype=biggest.dtype))
    return parts if len(parts) >= 2 else [contour]


def detect_objects(frame: np.ndarray) -> List[np.ndarray]:
    """Return the object contours in a preprocessed binary image.

    *frame* is the binary output of preprocess(). Only external
    contours are kept, and three false-object filters are applied:

    - size: a contour must cover between MIN_AREA_FRACTION and
      MAX_AREA_FRACTION of the frame (background specks and a
      whole-frame "object" are both rejected);
    - frame sprawl: a contour touching 3+ frame borders while
      covering more than 40% of the frame is background (e.g.
      letterbox black bars), not an object;
    - de-duplication: contours are considered largest-first, and a
      contour whose bounding box heavily overlaps / sits very
      close to an already-kept bigger one is dropped — one object,
      one contour, one center.

    The result is sorted left-to-right by bounding-box x so the
    order is stable from frame to frame.
    """
    contours, _ = cv2.findContours(frame, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    frame_h, frame_w = frame.shape[:2]
    frame_area = frame_h * frame_w
    min_area = max(500, MIN_AREA_FRACTION * frame_area)
    max_area = MAX_AREA_FRACTION * frame_area

    def is_frame_sprawl(contour):
        """True for background that hugs the frame (black bars etc.).

        A blob whose bounding box touches 3 or more frame borders
        AND covers more than 40% of the frame is the background /
        letterbox bars, not an object sitting in the scene. An
        object that merely touches one border (partially out of
        frame) or is smaller is kept.
        """
        if cv2.contourArea(contour) <= 0.40 * frame_area:
            return False
        x, y, w, h = cv2.boundingRect(contour)
        borders = ((x <= 1) + (y <= 1)
                   + (x + w >= frame_w - 1) + (y + h >= frame_h - 1))
        return borders >= 3

    candidates = [c for c in contours
                  if min_area <= cv2.contourArea(c) <= max_area
                  and not is_frame_sprawl(c)]

    # One blob can be two objects touching / overlapping: split
    # such blobs at their distance-transform peaks (see _split_blob).
    expanded = []
    for contour in candidates:
        expanded.extend(_split_blob(contour, min_area))
    candidates = expanded
    candidates.sort(key=cv2.contourArea, reverse=True)

    objects, kept_boxes = [], []
    for contour in candidates:
        box = _bbox(contour)
        if _is_duplicate(box, kept_boxes):
            continue
        objects.append(contour)
        kept_boxes.append(box)

    objects.sort(key=lambda c: cv2.boundingRect(c)[0])
    return objects
