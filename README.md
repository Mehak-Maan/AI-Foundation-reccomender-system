# AI Foundation Shade Recommender

Analyzes a facial image and recommends the Top 3 matching cosmetic
foundation shades, with confidence scores and reasoning.

## Setup

```bash
pip install -r requirements.txt
```

First run will auto-download the MediaPipe FaceLandmarker model (~a few MB,
one-time, needs internet). It's cached locally afterward as
`face_landmarker.task`.

## Usage

```bash
python3 main.py path/to/face_photo.jpg
```

Outputs:
- Console: sampled skin LAB color, per-region debug values, Top 3 shades
  with confidence % and reasoning.
- `result_debug.jpg`: visualization — detected skin regions overlaid on the
  photo, plus shade swatches for the Top 3 matches.
- `result.json`: machine-readable result.

## Architecture

```
image
  -> face_regions.py    (MediaPipe FaceLandmarker: 478 landmarks
                          -> forehead / L-cheek / R-cheek / jawline masks)
  -> skin_sampler.py     (gray-world white balance -> RGB->LAB conversion
                          -> percentile outlier clipping per region
                          -> weighted median blend across regions)
  -> shade_catalog.py    (Monk Skin Tone scale anchors x 3 undertones
                          = 30-shade synthetic catalog, in LAB)
  -> matcher.py           (CIEDE2000 Delta-E distance -> Top 3 rank
                          -> confidence via exponential decay of Delta-E
                          -> templated reasoning string)
  -> main.py              (orchestration, console + JSON + debug image output)
```

## Design Decisions / Talking Points for Demo

**Why MediaPipe FaceLandmarker over Haar cascades / dlib**
Gives 478 dense landmarks in one pass, robust across angles and lighting,
runs locally with no GPU requirement — lets us define precise polygon
regions instead of a single crude bounding box.

**Why sample 4 separate regions instead of the whole face**
Averaging the whole face pulls in eyes, brows, lips, nostrils, and hair
edges, all of which have very different colors from skin and would bias the
result. Forehead/cheeks/jaw are the largest clean skin patches.

**Why CIELAB instead of RGB**
RGB distance doesn't match human color perception and is highly sensitive to
lighting/exposure. LAB separates lightness (L) from true chromaticity (a*,
b*), which is far more stable across different lighting conditions and is
the standard color space for cosmetics/paint shade matching in industry.

**Why percentile-clip before averaging**
Shadows (too dark) and specular oily highlights (too bright) are outliers in
L* within a region. Clipping to the 25th-75th percentile before taking the
median removes these without needing an explicit shadow/highlight
classifier.

**Why weight forehead/jawline slightly higher than cheeks**
Cheeks are the most common location for blush/makeup, which can shift
sampled color away from the true base skin tone. Slightly down-weighting
cheeks reduces (not eliminates) this effect.

**Why CIEDE2000 (Delta-E 2000) instead of Euclidean RGB/LAB distance**
CIEDE2000 corrects for known non-uniformities in human color perception
(e.g. we're less sensitive to differences in some hue/chroma regions than
others). It's the industry-standard metric for "is this a good color
match," used in printing, textiles, and cosmetics.

**Why a synthetic catalog on the Monk Skin Tone scale**
No shade catalog was provided in the assessment. Google's Monk Skin Tone
scale is a public, research-backed 10-point scale designed specifically for
better skin tone representation (as opposed to Fitzpatrick, designed for UV
sensitivity). Expanding each anchor into Warm/Neutral/Cool undertone
variants in LAB space gives a realistic 30-shade catalog while keeping every
value fully transparent and free of proprietary brand data.

## Known Limitations (and how I'd fix them in production)

- **Single image, no color calibration reference** — ambient lighting color
  temperature can't be fully corrected without a reference (e.g. a gray
  card, or multi-shot HDR capture). Production systems often ask for a
  reference card in-frame or use a known-color calibration step.
- **Heuristic region weighting, not learned** — the forehead/cheek/jaw
  weights are manually chosen. With labeled ground-truth shade data, a
  small regression/classification model could learn optimal region weights
  and even predict shade directly from patch embeddings.
- **No explicit makeup/foundation detection model** — currently just
  down-weights cheeks. A dedicated makeup-segmentation model would be more
  precise, especially for heavier makeup.
- **Synthetic catalog, not a real product line's actual pigment
  measurements** — a production system would use the actual measured LAB
  values of each real product shade (measured with a spectrophotometer
  under standard illuminant), not colors derived from a display scale.
- **No Fitzpatrick/Monk-scale fairness validation set** — before shipping,
  this needs testing across a labeled, diverse dataset to check for
  systematic bias (e.g. does accuracy degrade at the darkest or lightest
  ends of the scale?).
- **Single face angle assumption** — no correction for extreme head pose;
  a very rotated face could put fewer "clean" pixels in an occluded cheek
  region. Could add a pose-quality check and warn/reject bad frames.
