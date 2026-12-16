"""main.py — Integrator: the full smart-glasses vision model.

Pipeline for every frame:

    frame -> preprocess -> detect_objects -> for each contour:
        classify_shape(contour)          (Part 1)
        detect_colour(frame, contour)    (Part 2)
        find_center(contour)             (Part 3)
        CenterSmoother.smooth(center)    (Part 3, steadies the marker)
        draw_center(frame, center)       (Part 3)
        + contour outline and a "Shape, Colour" label on the frame

Run:
    python main.py                          # default camera (index 0)
    python main.py 1                        # camera index 1 (e.g. DroidCam)
    python main.py 2                        # camera index 2
    python main.py video.mp4                # a video file
    python main.py video.mp4 --save out.mp4
    python main.py video.mp4 --no-display --save out.mp4   # headless

Press q to quit in display mode.
"""

import argparse
import time
from collections import Counter, deque

import cv2

from center import CenterSmoother, draw_center, find_center
from colour import COLOR_RANGES, detect_colour
from detection import detect_objects, preprocess
from shape import classify_shape


class CenterTracker:
    """One CenterSmoother + shape/colour history per object across frames.

    A single shared smoother is wrong for more than one object: it
    averages DIFFERENT objects' centers together and produces
    ghost / extra centers between them. The tracker instead keeps
    a separate smoother and label history per object: each new center
    is matched to the nearest existing track within MATCH_DISTANCE pixels
    (that is the same object, moved a little), an unmatched center starts
    a new track, and tracks not seen for MAX_MISSED frames in a row
    are dropped.
    """

    MATCH_DISTANCE = 100
    MAX_MISSED = 10

    def __init__(self, window_size=5):
        self.window_size = window_size
        self.tracks = []  # {"smoother", "center", "shapes", "colours", "missed", "seen"}

    def begin_frame(self):
        for track in self.tracks:
            track["seen"] = False

    def update(self, center, shape=None, colour=None):
        """Match *center* to a track and return stabilized (center, shape, colour)."""
        best, best_dist = None, self.MATCH_DISTANCE
        for track in self.tracks:
            if track["seen"]:
                continue
            tx, ty = track["center"]
            dist = ((center[0] - tx) ** 2 + (center[1] - ty) ** 2) ** 0.5
            if dist < best_dist:
                best, best_dist = track, dist
        if best is None:
            best = {
                "smoother": CenterSmoother(self.window_size),
                "center": center,
                "shapes": deque(maxlen=self.window_size),
                "colours": deque(maxlen=self.window_size),
                "missed": 0,
                "seen": True,
            }
            self.tracks.append(best)
        smoothed = best["smoother"].smooth(center)
        best["center"] = smoothed if smoothed is not None else center
        if shape is not None:
            best["shapes"].append(shape)
        if colour is not None:
            best["colours"].append(colour)
        best["missed"] = 0
        best["seen"] = True

        if shape is None and colour is None:
            return best["center"]

        stable_shape = (
            Counter(best["shapes"]).most_common(1)[0][0]
            if best["shapes"]
            else shape
        )
        if colour is None:
            return best["center"], stable_shape

        stable_colour = (
            Counter(best["colours"]).most_common(1)[0][0]
            if best["colours"]
            else colour
        )
        return best["center"], stable_shape, stable_colour

    def end_frame(self):
        kept = []
        for track in self.tracks:
            if not track["seen"]:
                track["missed"] += 1
            if track["missed"] <= self.MAX_MISSED:
                kept.append(track)
        self.tracks = kept


# ---------------------------------------------------------------------------
# Display helpers — the demo UI drawn over the camera frame
# ---------------------------------------------------------------------------

# Representative BGR colour for each colour name in colour.COLOR_RANGES,
# used to tint the label chip's side dot.
COLOUR_BGR = {
    # Neutral colours
    "Black": (30, 30, 30),
    "White": (240, 240, 240),
    "Gray": (140, 140, 140),

    # Reds, Pinks, and Maroon
    "Pink": (180, 120, 220),
    "Maroon": (30, 20, 130),
    "Red": (40, 40, 220),

    # Oranges, Browns, and Yellows
    "Brown": (40, 70, 120),
    "Orange": (0, 140, 255),
    "Beige": (195, 225, 245),
    "Yellow": (0, 220, 220),

    # Greens
    "Dark Green": (35, 110, 35),
    "Green": (60, 180, 60),

    # Shades of Blue
    "Teal": (140, 140, 20),
    "Navy Blue": (130, 30, 20),
    "Sky Blue": (235, 190, 110),
    "Royal Blue": (210, 75, 45),
    "Indigo": (150, 30, 85),

    # Purples
    "Purple": (180, 60, 140),
}

assert set(COLOUR_BGR) == set(COLOR_RANGES), (
    f"Shade mismatch between main.COLOUR_BGR and colour.COLOR_RANGES: "
    f"{set(COLOUR_BGR) ^ set(COLOR_RANGES)}"
)


def _blend_rect(frame, x1, y1, x2, y2, color, alpha=0.65):
    """Fill a rectangle with a semi-transparent colour."""
    x1, y1 = max(x1, 0), max(y1, 0)
    x2 = min(x2, frame.shape[1])
    y2 = min(y2, frame.shape[0])
    if x2 <= x1 or y2 <= y1:
        return
    roi = frame[y1:y2, x1:x2]
    cv2.rectangle(roi, (0, 0), (roi.shape[1], roi.shape[0]),
                  color, thickness=cv2.FILLED)
    cv2.addWeighted(roi, alpha, frame[y1:y2, x1:x2], 1 - alpha, 0,
                    frame[y1:y2, x1:x2])


def _draw_label_chip(frame, x, y, w, h, text, colour_name):
    """Draw a dark label chip: colour dot + "Shape, Colour".

    Sits just above the object's bounding box; if there is no
    room above, it goes inside the box's top-left corner instead.
    """
    font, scale, thick = cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2
    (tw, th), _ = cv2.getTextSize(text, font, scale, thick)
    chip_w, chip_h = tw + 34, th + 18
    chip_x = min(max(x, 0), max(frame.shape[1] - chip_w, 0))
    chip_y = y - chip_h - 6
    if chip_y < 40:
        chip_x = min(x + 6, max(frame.shape[1] - chip_w, 0))
        chip_y = min(y + 6, max(frame.shape[0] - chip_h, 0))
    _blend_rect(frame, chip_x, chip_y, chip_x + chip_w,
                chip_y + chip_h, (20, 20, 20), alpha=0.7)
    cv2.rectangle(frame, (chip_x, chip_y), (chip_x + chip_w,
                  chip_y + chip_h), (255, 255, 255), 1, cv2.LINE_AA)
    dot = COLOUR_BGR.get(colour_name, (200, 200, 200))
    cv2.circle(frame, (chip_x + 13, chip_y + chip_h // 2), 6, dot,
               -1, cv2.LINE_AA)
    cv2.circle(frame, (chip_x + 13, chip_y + chip_h // 2), 6,
               (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(frame, text, (chip_x + 26, chip_y + chip_h // 2
                + th // 2), font, scale, (255, 255, 255), thick,
                cv2.LINE_AA)


def _draw_header(frame, n_objects, fps=None):
    """Top bar: title on the left, object count (+ FPS) on the right."""
    width = frame.shape[1]
    _blend_rect(frame, 0, 0, width, 34, (15, 15, 15), alpha=0.75)
    cv2.putText(frame, "SMART GLASSES - LIVE DETECTION", (12, 23),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2,
                cv2.LINE_AA)
    right = f"Objects: {n_objects}"
    if fps:
        right += f"   FPS: {fps:.0f}"
    (tw, _), _ = cv2.getTextSize(right, cv2.FONT_HERSHEY_SIMPLEX,
                                 0.6, 2)
    cv2.putText(frame, right, (width - tw - 12, 23),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (120, 255, 120), 2,
                cv2.LINE_AA)


def process_frame(frame, tracker=None, fps=None):
    """Run the whole model on one frame and return the annotated frame.

    *tracker* is an optional CenterTracker that smooths each
    object's center and stabilizes shape/colour labels across frames.
    *fps*, when given, is shown in the header bar.
    """
    binary = preprocess(frame)
    contours = detect_objects(binary)

    # Pass 1: measure everything on the CLEAN frame before drawing overlays.
    if tracker is not None:
        tracker.begin_frame()
    items = []
    for contour in contours:
        shape = classify_shape(contour)
        colour = detect_colour(frame, contour)
        center = find_center(contour)
        if tracker is not None:
            center, shape, colour = tracker.update(center, shape, colour)
        items.append((contour, shape, colour, center))
    if tracker is not None:
        tracker.end_frame()

    # Pass 2: draw outlines, center markers and label chips.
    for contour, shape, colour, center in items:
        cv2.drawContours(frame, [contour], -1, (0, 255, 0), 2,
                         cv2.LINE_AA)
        draw_center(frame, center)
        x, y, w, h = cv2.boundingRect(contour)
        _draw_label_chip(frame, x, y, w, h, f"{shape}, {colour}",
                         colour)

    _draw_header(frame, len(contours), fps)
    return frame


def open_source(source):
    """Open a camera index or a video file and return the capture."""
    if source.isdigit():
        index = int(source)
        for api in (cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY):
            cap = cv2.VideoCapture(index, api)
            if cap.isOpened():
                return cap
            cap.release()
        return None
    cap = cv2.VideoCapture(source)
    return cap if cap.isOpened() else None


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source", nargs="?", default="0",
                    help="video file path, or 0 for webcam (default: 0)")
    ap.add_argument("--save", default=None,
                    help="also write the annotated video to this .mp4 file")
    ap.add_argument("--no-display", action="store_true",
                    help="don't open a window (headless run)")
    args = ap.parse_args()

    cap = open_source(args.source)
    if cap is None:
        raise SystemExit(f"could not open video source: {args.source!r} "
                         "(for a camera index, make sure that camera / "
                         "DroidCam is connected and its app is running)")

    writer = None
    if args.save:
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        writer = cv2.VideoWriter(args.save,
                                 cv2.VideoWriter_fourcc(*"mp4v"),
                                 fps, (w, h))

    tracker = CenterTracker(window_size=5)
    is_camera = args.source.isdigit()
    frames = 0
    failed_reads = 0
    fps = None
    last_tick = time.perf_counter()
    while True:
        ok, frame = cap.read()
        if not ok:
            if not is_camera:
                break
            failed_reads += 1
            if failed_reads >= 30:
                print("Camera lost / disconnected — no frames for "
                      "30 reads in a row, stopping.")
                break
            continue
        failed_reads = 0
        now = time.perf_counter()
        instant = 1.0 / max(now - last_tick, 1e-6)
        fps = instant if fps is None else 0.9 * fps + 0.1 * instant
        last_tick = now
        frame = process_frame(frame, tracker, fps=fps)
        frames += 1
        if writer is not None:
            writer.write(frame)
        if not args.no-display:
            cv2.imshow("Smart Glasses - shape, colour, center (q to quit)",
                       frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    if writer is not None:
        writer.release()
    if not args.no_display:
        cv2.destroyAllWindows()
    print(f"done - processed {frames} frames"
          + (f", saved to {args.save}" if args.save else ""))


if __name__ == "__main__":
    main()
