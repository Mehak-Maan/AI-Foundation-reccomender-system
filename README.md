# AI Foundation Shade Recommender

Analyzes a facial image and recommends the Top 3 matching cosmetic foundation shades from a catalog of 777 real-world products, complete with confidence scores, reasoning, and a Virtual Try-On simulator.

## Setup

```bash
pip install -r requirements.txt
```

First run will auto-download the MediaPipe FaceLandmarker model (~a few MB, one-time, needs internet). It's cached locally afterward as `face_landmarker.task`.

## Usage

```bash
streamlit run app.py
```

Outputs:
- Interactive Streamlit Web UI.
- Analyzes skin tone (ITA° & Undertones) using robust color constancy algorithms.
- Recommends Top 3 shades based on exact CIEDE2000 color distance.
- Features a Virtual Try-On slider to visualize the foundation on the user's face.

## Architecture

```
image
  -> face_detection.py    (MediaPipe FaceMesh: 468 landmarks -> bounding box)
  -> preprocessing.py     (Minkowski p-norm Color Constancy -> Denoising)
  -> skin_regions.py      (Forehead / L-cheek / R-cheek / Jawline geometric masks, excluding eyes/lips)
  -> skin_tone.py         (RGB->LAB -> 30-70 percentile clipping -> weighted median blend -> ITA/Undertone)
  -> shade_matching.py    (777 Real-world Shade Catalog -> CIEDE2000 Delta-E distance -> Top 3 rank)
  -> app.py               (Streamlit orchestration, Virtual Try-On, JSON report generation)
```

## Design Decisions / Talking Points for Demo

**Why MediaPipe FaceMesh over Haar cascades / dlib**
Gives 468 dense landmarks in one pass, robust across angles and lighting, runs locally with no GPU requirement — lets us define precise polygon regions and exclusion zones (eyes, eyebrows, lips) instead of a single crude bounding box.

**Why sample 4 separate regions instead of the whole face**
Averaging the whole face pulls in eyes, brows, lips, nostrils, and hair edges, all of which have very different colors from skin and would bias the result. Forehead, cheeks, and jawline are the largest clean skin patches.

**Why CIELAB instead of RGB**
RGB distance doesn't match human color perception and is highly sensitive to lighting/exposure. LAB separates lightness (L) from true chromaticity (a*, b*), which is far more stable across different lighting conditions and is the standard color space for cosmetics/paint shade matching in the industry.

**Why percentile-clip (30-70) before averaging**
Shadows (too dark, acne marks, scars) and specular oily highlights (too bright, forehead glare) are outliers in L* within a region. Clipping to the 30th-70th percentile before taking the median removes these robustly without needing an explicit shadow/highlight or blemish classifier.

**Why weight forehead (50%) higher than jawline/cheeks**
Cheeks are the most common location for blush/makeup, and male jawlines often have stubble/beard shadows which artificially darken the skin tone. Weighting the forehead at 50% ensures the most reliable, even-toned, and makeup-free zone drives the recommendation.

**Why CIEDE2000 (Delta-E 2000) instead of Euclidean RGB/LAB distance**
CIEDE2000 corrects for known non-uniformities in human color perception. It's the industry-standard metric for "is this a good color match," used in printing, textiles, and cosmetics.

**Real-World Catalog Integration**
The system evaluates against 777 authentic foundation product shades across 5 global cosmetic lines (MAC, Estée Lauder, L'Oréal, FENTY BEAUTY, Maybelline), providing highly actionable real-world recommendations rather than synthetic color scales.

## Known Limitations (and how I'd fix them in production)

- **Single image, no color calibration reference** — ambient lighting color temperature can't be fully corrected without a reference (e.g., a gray card). Production systems often ask for a reference card in-frame or use a known-color calibration step.
- **Heuristic region weighting, not learned** — the forehead/cheek/jaw weights are manually chosen. With labeled ground-truth shade data, a small regression/classification model could learn optimal region weights and even predict shade directly from patch embeddings.
- **No explicit makeup/foundation detection model** — currently just down-weights cheeks. A dedicated makeup-segmentation model would be more precise, especially for heavier makeup.
- **Single face angle assumption** — no correction for extreme head pose; a very rotated face could put fewer "clean" pixels in an occluded cheek region. Could add a pose-quality check and warn/reject bad frames.
