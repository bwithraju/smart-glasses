"""Main integrator script for the Smart Glasses OpenCV vision pipeline."""

import cv2

from detection import preprocess, detect_objects
from shape import classify_shape
from colour import detect_colour
from center import find_center, draw_center, CenterSmoother


def main() -> None:
    """Run the real-time Smart Glasses vision pipeline.

    Opens the default camera via cv2.VideoCapture(0), processes each frame,
    detects object contours, runs shape/colour/center analysis on each contour,
    annotates and displays/saves the output, and exits on 'q'.
    """
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Could not open video source (cv2.VideoCapture(0)).")

    smoother = CenterSmoother(window_size=5)

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # TODO: Preprocess frame
            processed = preprocess(frame)

            # TODO: Detect object contours
            contours = detect_objects(processed)

            for contour in contours:
                # TODO: Part 1 — Classify shape
                shape_label = classify_shape(contour)

                # TODO: Part 2 — Detect colour
                colour_label = detect_colour(frame, contour)

                # TODO: Part 3 — Find, smooth, and draw center
                raw_center = find_center(contour)
                center = smoother.smooth(raw_center)
                if center is not None:
                    frame = draw_center(frame, center)

                # TODO: Annotate contour with shape_label and colour_label on frame
                _ = (shape_label, colour_label)

            # TODO: Display (and optionally save) annotated frame
            cv2.imshow("Smart Glasses Vision", frame)

            # Quit on 'q'
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
