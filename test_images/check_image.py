"""Check the model on one image file.

Usage:
    python check_image.py <image.png> [--save out.png]

Loads the image, runs the full model on it (shape, colour, centre
+ labels), shows the annotated result until you press `q`, and
saves it as `annotated-<name>.png` next to the input (or to
--save). Run it from the folder that holds main.py.
"""
import argparse
import os
import sys

import cv2

# `main` lives in the smart-glasses folder: run this script from
# there (`python check_image.py <image.png>`), so the current
# folder is on the path. The script's own folder is added too.
sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

try:
    from main import CenterTracker, process_frame
except ImportError:
    raise SystemExit(
        "could not import main.py — run this from the folder that "
        "holds main.py, e.g.:\n"
        "  cd smart-glasses\n"
        "  python check_image.py <image.png>")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("image", help="image file to check")
    ap.add_argument("--save", default=None,
                    help="where to save the annotated image")
    args = ap.parse_args()

    frame = cv2.imread(args.image)
    if frame is None:
        raise SystemExit(f"could not read image: {args.image!r}")

    out = process_frame(frame, CenterTracker(window_size=5))
    save_path = args.save or os.path.join(
        os.path.dirname(os.path.abspath(args.image)),
        "annotated-" + os.path.basename(args.image))
    cv2.imwrite(save_path, out)
    print(f"saved annotated image to {save_path}")
    print("press q in the window to close it")
    cv2.imshow("Smart Glasses - check image (q to quit)", out)
    while True:
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
