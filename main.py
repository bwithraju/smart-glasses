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

import cv2

from center import CenterSmoother, draw_center, find_center
from colour import detect_colour
from detection import detect_objects, preprocess
from shape import classify_shape


class CenterTracker:
    """One CenterSmoother per object, matched across frames.

    A single shared smoother is wrong for more than one object: it
    averages DIFFERENT objects' centers together and produces
    ghost / extra centers between them. The tracker instead keeps
    a separate smoother per object: each new center is matched to
    the nearest existing track within MATCH_DISTANCE pixels (that
    is the same object, moved a little), an unmatched center starts
    a new track, and tracks not seen for MAX_MISSED frames in a row
    are dropped.
    """

    MATCH_DISTANCE = 100
    MAX_MISSED = 10

    def __init__(self, window_size=5):
        self.window_size = window_size
        self.tracks = []  # {"smoother", "center", "missed", "seen"}

    def begin_frame(self):
        for track in self.tracks:
            track["seen"] = False

    def update(self, center):
        """Match *center* to a track and return its smoothed center."""
        best, best_dist = None, self.MATCH_DISTANCE
        for track in self.tracks:
            if track["seen"]:
                continue
            tx, ty = track["center"]
            dist = ((center[0] - tx) ** 2 + (center[1] - ty) ** 2) ** 0.5
            if dist < best_dist:
                best, best_dist = track, dist
        if best is None:
            best = {"smoother": CenterSmoother(self.window_size),
                    "center": center, "missed": 0, "seen": True}
            self.tracks.append(best)
        smoothed = best["smoother"].smooth(center)
        best["center"] = smoothed if smoothed is not None else center
        best["missed"] = 0
        best["seen"] = True
        return best["center"]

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

# Representative BGR colour for each colour name, used to tint the
# label chip's side dot so the chip itself shows the detected colour.
COLOUR_BGR = {
    "Red": (40, 40, 220), "Orange": (0, 140, 255),
    "Yellow": (0, 220, 220), "Green": (60, 180, 60),
    "Blue": (220, 120, 40), "Purple": (180, 60, 140),
    "Pink": (180, 120, 220), "Brown": (40, 70, 120),
    "Black": (30, 30, 30), "White": (240, 240, 240),
    "Gray": (140, 140, 140),
}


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
        # No room above (object near the top / header bar): put the
        # chip INSIDE the object's own box, top-left. Below-the-box
        # placement is not used — with objects stacked close
        # together it lands on the neighbour and the labels look
        # swapped.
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
    object's center separately across frames. *fps*, when given,
    is shown in the header bar.
    """
    binary = preprocess(frame)
    contours = detect_objects(binary)

    # Pass 1: measure everything on the CLEAN frame. Drawing must
    # not happen yet — a label chip or outline drawn for one object
    # can land inside a neighbouring object's area and corrupt its
    # measured colour.
    if tracker is not None:
        tracker.begin_frame()
    items = []
    for contour in contours:
        shape = classify_shape(contour)
        colour = detect_colour(frame, contour)
        center = find_center(contour)
        if tracker is not None:
            center = tracker.update(center)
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
    """Open a camera index or a video file and return the capture.

    A pure number means a camera index (0 = default / inbuilt,
    1, 2, ... = USB / virtual cameras like DroidCam). On Windows a
    virtual camera such as DroidCam is usually visible only through
    the DirectShow backend, and OpenCV's default backend can miss
    it entirely ("Camera index out of range"), so for a camera we
    try DirectShow first, then Media Foundation, then the default.
    Anything that is not a pure number is treated as a file path.
    Returns None if nothing could be opened.
    """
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
                break  # a file source has simply reached its end
            # A camera can drop the odd frame; only a long run of
            # failures in a row means it is really gone.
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
        if not args.no_display:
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
