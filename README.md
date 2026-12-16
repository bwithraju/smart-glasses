# Smart Glasses — OpenCV Vision Model

Real-time object analysis pipeline for smart glasses built with OpenCV. A shared detection stage extracts object contours from each video frame, and **three parallel parts (`shape`, `colour`, `center`)** all run on the same detected contour before the integrator annotates and displays the result.

## Architecture

1. **Shared Base (`detection.py`)** — Preprocesses each video frame and extracts object contours.
2. **Parallel Feature Modules** (all operate on the same contour):
   - **Part 1 (`shape.py`)** — Classifies the geometric shape of the contour.
   - **Part 2 (`colour.py`)** — Detects the dominant colour inside the contour using HSV values.
   - **Part 3 (`center.py`)** — Computes the contour center, smooths coordinates across frames, and draws the crosshair + label.
3. **Integrator (`main.py`)** — Captures video frames, wires `detection` and the three parallel modules together, displays/saves the annotated feed, and exits on `q`.

## File Structure

```text
smart-glasses/
├── detection.py       # Shared base: frame preprocessing and contour detection
├── shape.py           # Part 1: contour shape classification
├── colour.py          # Part 2: HSV colour detection inside contour mask
├── center.py          # Part 3: center calculation, smoothing, and drawing
├── main.py            # Integrator: video capture loop and frame annotation
├── requirements.txt   # Python dependencies
├── test_model.py      # End-to-end model tests
├── test_center.py     # Center-determination tests
├── test_edgecases.py  # Edge-case tests (held objects, rounded rectangles, ...)
├── EDGE_CASES.md      # What the model handles, and what it cannot
├── test_images/       # Test scenes to check the model on (see below)
├── .gitignore         # Standard Python / video / IDE ignores
└── README.md          # Project documentation and workflow
```

## Function Contracts

### `detection.py` (Owner: Shared)
- `preprocess(frame) -> processed_frame`: Converts frame to grayscale, applies blur, and prepares threshold/edge image for contour extraction.
- `detect_objects(frame) -> list[contour]`: Finds and filters object contours from the preprocessed frame.

### `shape.py` (Part 1)
- `classify_shape(contour) -> str`: Returns the shape name (e.g., `Triangle`, `Square`, `Rectangle`, `Circle`, `Polygon`).

### `colour.py` (Part 2)
- `detect_colour(frame, contour) -> str`: Returns the dominant colour shade name (18 shades: Black, White, Gray, Pink, Maroon, Red, Brown, Orange, Beige, Yellow, Dark Green, Green, Teal, Navy Blue, Sky Blue, Royal Blue, Indigo, Purple) computed from the HSV values inside the contour mask.

### `center.py` (Part 3)
- `find_center(contour) -> (cx, cy)`: Computes the center using `cv2.moments` with a fallback when `m00 == 0`.
- `draw_center(frame, center) -> frame`: Draws a crosshair and `(cx, cy)` coordinate label on the frame.
- `CenterSmoother(window_size=5)`:
  - `smooth(center) -> (cx, cy) | None`: Returns the averaged center over recent frames.

### `main.py` (Integrator)
- `main()`: Opens the camera (index argument, default 0) or a video file, runs the frame loop calling `preprocess`, `detect_objects`, `classify_shape`, `detect_colour`, `find_center`, stabilizes each object's centre and shape/colour label across frames (`CenterTracker`), displays/saves the annotated frame, and quits on `'q'`.

## Setup & Run

```bash
pip install -r requirements.txt
python main.py
```

## Test Images

Ten test scenes live in `test_images/`, each drawn with known shapes and colours so the model's reading can be checked against the expected result. Run one with the helper script (from the repo root — it shows the annotated image until you press `q`, and saves it as `annotated-<name>.png` next to the input):

```bash
python test_images/check_image.py test_images/01-basic-shapes.png
```

`test_images/RESULTS.md` lists what the model reads on each scene, and `test_images/expected/` holds the annotated output image for each scene, so the expected reading can be seen directly. If a live reading differs from it, the camera light or angle is the difference.

### 01 — Basic shapes

Expected: Red Rectangle, Royal Blue Circle, Green Triangle.

![Basic shapes](test_images/01-basic-shapes.png)

Model output:

![Basic shapes — model output](test_images/expected/annotated-01-basic-shapes.png)

### 02 — Rounded rectangles

Expected: 3x Rectangle (red r40, royal blue r70, yellow r20) — not Circle.

![Rounded rectangles](test_images/02-rounded-rectangles.png)

Model output:

![Rounded rectangles — model output](test_images/expected/annotated-02-rounded-rectangles.png)

### 03 — Object held in a hand

Expected: Indigo Rectangle (centre ~320, 200) + the hand as a second object.

![Held object](test_images/03-held-object.png)

Model output:

![Held object — model output](test_images/expected/annotated-03-held-object.png)

### 04 — White charger on a checkered cloth

Expected: White Rectangle charger (centre ~480, 350). Cloth fragments may also appear — the demo background should be kept plain.

![Charger on cloth](test_images/04-charger-on-cloth.png)

Model output:

![Charger on cloth — model output](test_images/expected/annotated-04-charger-on-cloth.png)

### 05 — Dark colours

Expected: Navy Blue Circle, Black Rectangle, Maroon Triangle.

![Dark colours](test_images/05-dark-colours.png)

Model output:

![Dark colours — model output](test_images/expected/annotated-05-dark-colours.png)

### 06 — White objects on a wooden desk

Expected: White Rectangle (paper) + White Circle (bowl) on wood.

![White on wood](test_images/06-white-on-wood.png)

Model output:

![White on wood — model output](test_images/expected/annotated-06-white-on-wood.png)

### 07 — Touching circles

Expected: 2x Royal Blue Circle (split, centres ~300, 360 and ~490, 360) + 1x Red Circle.

![Touching circles](test_images/07-touching-circles.png)

Model output:

![Touching circles — model output](test_images/expected/annotated-07-touching-circles.png)

### 08 — Rotated shapes

Expected: Red Square (rotated 30 deg), Green Rectangle (rotated), Royal Blue Circle (tilted ellipse).

![Rotated shapes](test_images/08-rotated-shapes.png)

Model output:

![Rotated shapes — model output](test_images/expected/annotated-08-rotated-shapes.png)

### 09 — All colours

Expected: Red, Orange, Yellow, Green, Royal Blue, Purple, Pink, Brown, Gray circles (3 per row).

![All colours](test_images/09-all-colours.png)

Model output:

![All colours — model output](test_images/expected/annotated-09-all-colours.png)

### 10 — Ring and square

Expected: Royal Blue Circle (ring — centre lands in the hole) + Red Square.

![Ring and square](test_images/10-ring-and-square.png)

Model output:

![Ring and square — model output](test_images/expected/annotated-10-ring-and-square.png)

## Contributors

Work so far, divided between the two of us:

- **Raju Maurya** — shared detection base (`detection.py`, including the held-object and patterned-surface fixes), centre determination (`center.py`), main pipeline (`main.py`) and README.
- **Shreya Verma (shreya20250047-cyber)** — shape classification (`shape.py`), colour detection (`colour.py`: HSV colour naming, circular hue mean, median saturation/brightness), testing (`test_model.py`, `test_center.py`, `test_edgecases.py`, test images and expected model outputs in `test_images/`), requirements and edge-case notes (`EDGE_CASES.md`).

## Branching & PR Workflow

- **One branch per person**, named `<name>/<part>` (for example: `raju/center`).
- Open Pull Requests into `main` and merge in the following order to avoid integration conflicts:
  1. `detection`
  2. `center`
  3. `shape`
  4. `colour`
