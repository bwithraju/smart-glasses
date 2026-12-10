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


def detect_objects(frame: np.ndarray) -> List[np.ndarray]:
    """Return the object contours in a preprocessed binary image.

    *frame* is the binary output of preprocess(). Only external
    contours are kept, and two false-object filters are applied:

    - size: a contour must cover between MIN_AREA_FRACTION and
      MAX_AREA_FRACTION of the frame (background specks and a
      whole-frame "object" are both rejected);
    - de-duplication: contours are considered largest-first, and a
      contour whose bounding box heavily overlaps / sits very
      close to an already-kept bigger one is dropped — one object,
      one contour, one center.

    The result is sorted left-to-right by bounding-box x so the
    order is stable from frame to frame.
    """
    contours, _ = cv2.findContours(frame, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    frame_area = frame.shape[0] * frame.shape[1]
    min_area = max(500, MIN_AREA_FRACTION * frame_area)
    max_area = MAX_AREA_FRACTION * frame_area

    candidates = [c for c in contours
                  if min_area <= cv2.contourArea(c) <= max_area]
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
