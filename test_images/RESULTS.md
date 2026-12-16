# Test images — what the model reads

Each image was run through the current model once, on this machine. Your live run should match; if a reading differs, the camera light or angle is the difference.

Check an image with (from the repo root):

```
python test_images/check_image.py test_images/01-basic-shapes.png
```

(`python main.py <image.png>` also works, but the window closes after one frame — check_image.py waits for `q`.)

## 01-basic-shapes.png

- Expected: Red Rectangle, Royal Blue Circle, Green Triangle
- Model read: Rectangle Red at (209, 359), Circle Royal Blue at (541, 361), Triangle Green at (819, 399)

## 02-rounded-rectangles.png

- Expected: 3x Rectangle (red r40, royal blue r70, yellow r20) — NOT Circle
- Model read: Rectangle Red at (199, 369), Rectangle Royal Blue at (489, 369), Rectangle Yellow at (779, 369)

## 03-held-object.png

- Expected: Indigo Rectangle (centre ~320,200) + the hand as a second object
- Model read: Polygon Orange at (319, 391), Rectangle Indigo at (319, 206)

## 04-charger-on-cloth.png

- Expected: White Rectangle charger (centre ~480,350); cloth fragments may also appear — demo background should be plain
- Model read: Rectangle White at (484, 350)

## 05-dark-colours.png

- Expected: Navy Blue Circle, Black Rectangle, Maroon Triangle
- Model read: Circle Navy Blue at (181, 361), Rectangle Black at (479, 359), Triangle Maroon at (779, 399)

## 06-white-on-wood.png

- Expected: White Rectangle (paper) + White Circle (bowl) on wood
- Model read: Rectangle White at (299, 359), Circle White at (700, 361)

## 07-touching-circles.png

- Expected: 2x Royal Blue Circle (split, centres ~300,360 and ~490,360) + 1x Red Circle
- Model read: Circle Royal Blue at (289, 359), Circle Royal Blue at (500, 359), Circle Red at (759, 358)

## 08-rotated-shapes.png

- Expected: Red Square (rotated 30 deg), Green Rectangle (rotated), Royal Blue Circle (tilted ellipse)
- Model read: Square Red at (199, 359), Rectangle Green at (499, 359), Circle Royal Blue at (799, 359)

## 09-all-colours.png

- Expected: Red, Orange, Yellow, Green, Royal Blue, Purple, Pink, Brown, Gray circles (3 per row)
- Model read: Circle Green at (160, 380), Circle Pink at (159, 599), Circle Red at (160, 160), Circle Royal Blue at (460, 380), Circle Orange at (460, 160), Circle Brown at (459, 598), Circle Yellow at (760, 160), Circle Gray at (760, 599), Circle Purple at (759, 381)

## 10-ring-and-square.png

- Expected: Royal Blue Circle (ring — centre lands in the hole) + Red Square
- Model read: Circle Royal Blue at (301, 361), Square Red at (719, 359)

