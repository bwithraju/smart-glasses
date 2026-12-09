# Smart Glasses — OpenCV Vision Model

Real-time object analysis pipeline for smart glasses built with OpenCV. A shared detection stage extracts object contours from each video frame, and **three parallel parts (`shape`, `colour`, `center`)** all run on the same detected contour before the integrator annotates and displays the result.

## Architecture

1. **Shared Base (`detection.py`)** — Preprocesses each video frame and extracts object contours.
2. **Parallel Feature Modules** (all operate on the same contour):
   - **Part 1 (`shape.py`)** — Classifies the geometric shape of the contour.
   - **Part 2 (`colour.py`)** — Detects the dominant colour inside the contour using HSV mean values.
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
- `detect_colour(frame, contour) -> str`: Returns the dominant colour name computed from the HSV mean inside the contour mask.

### `center.py` (Part 3)
- `find_center(contour) -> (cx, cy)`: Computes the center using `cv2.moments` with a fallback when `m00 == 0`.
- `draw_center(frame, center) -> frame`: Draws a crosshair and `(cx, cy)` coordinate label on the frame.
- `CenterSmoother(window_size=5)`:
  - `smooth(center) -> (cx, cy) | None`: Returns the averaged center over recent frames.

### `main.py` (Integrator)
- `main()`: Opens `cv2.VideoCapture(0)`, runs the frame loop calling `preprocess`, `detect_objects`, `classify_shape`, `detect_colour`, `find_center` / `CenterSmoother.smooth` / `draw_center`, displays/saves the annotated frame, and quits on `'q'`.

## Setup & Run

```bash
pip install -r requirements.txt
python main.py
```

## Branching & PR Workflow

- **One branch per person**, named `<name>/<part>` (for example: `raju/center`).
- Open Pull Requests into `main` and merge in the following order to avoid integration conflicts:
  1. `detection`
  2. `center`
  3. `shape`
  4. `colour`
