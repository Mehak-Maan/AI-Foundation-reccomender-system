# Project Decision Record & Live Demo Pitch Script — AI Foundation Shade Recommender

## 1. Executive Summary & Context
- **Project Goal:** Automated facial image analysis for foundation shade recommendation across 777 authentic cosmetic product shades.
- **Assessment Scope:** 10–15 minute live demonstration evaluating computer vision approach, shade matching accuracy, lighting robustness, and technical decision-making.

---

## 2. Key Architecture Decisions & Trade-Offs

### Decision 1: MediaPipe 478 Landmarks over Haar / Dlib / YOLOV8
- **Rationale:** MediaPipe FaceLandmarker provides dense 3D facial topology in a single fast CPU-friendly pass without requiring heavy GPU infrastructure.
- **Trade-off:** Denser landmarks require explicit polygon extraction logic for skin sub-regions, which was implemented in `utils/skin_regions.py`.

### Decision 2: CIELAB + CIEDE2000 Metric over RGB Distance
- **Rationale:** Euclidean RGB distance treats color as a 3D box, ignoring human eye sensitivity curves. CIELAB separates lightness ($L^*$) from chromaticity ($a^*, b^*$), and CIEDE2000 corrects for hue non-linearities.
- **Trade-off:** CIEDE2000 calculation has slightly higher CPU overhead than Euclidean distance, but runs under 10ms for 777 catalog shades using Scikit-Image vectors.

### Decision 3: $25^{\text{th}}–75^{\text{th}}$ Percentile Outlier Clipping & Region Weighting
- **Rationale:** Cheek regions are highly susceptible to blush or residual makeup. By placing 70% weight on forehead + jawline and applying percentile clipping on $L^*$, specular oily highlights and dark shadows are filtered out automatically.

---

## 3. Live Demonstration Pitch Script (10–15 Minutes Walkthrough)

### Segment 1: Introduction & Problem Context (2 Minutes)
- *Greeting & Goal:* Introduce the problem of finding foundation matches across varying skin tones and lighting conditions.
- *Solution Overview:* Explain the hybrid CV and color science pipeline that maps human facial skin tones directly to standard CIELAB coordinates.

### Segment 2: Live Architecture & Computer Vision Walkthrough (4 Minutes)
- *Image Upload / Camera Stream:* Demonstrate uploading a sample face image or capturing live from webcam.
- *Face Detection & Region Masking:* Enable the **Region Overlay** toggle. Show how MediaPipe isolates Forehead, Cheeks, and Jawline while excluding eyes, brows, and lips.
- *Lighting & Outlier Filtering:* Explain Gray-World white balancing and $25^{\text{th}}–75^{\text{th}}$ percentile lightness clipping to handle oily skin reflections and shadows.

### Segment 3: Recommendation Results & Explainable AI (4 Minutes)
- *Top 3 Matching:* Show the recommended shades with confidence percentages and side-by-side color swatches.
- *Brand Filtering:* Demonstrate switching between **All Brands (777 shades)** and **Single Brand (e.g., Fenty Beauty / MAC)** filter modes.
- *Explainable Rationale:* Highlight the automatically generated text explanation covering lightness level, undertone match (Warm/Cool/Neutral), and Individual Typology Angle ($\text{ITA}^\circ$).

### Segment 4: Limitations & Production Scaling (3 Minutes)
- *Current Limitations:* Lack of physical spectrophotometer reference cards in consumer photos; reliance on heuristic region weights.
- *Production Roadmap:*
  1. Train a lightweight CNN/Transformer model for learned region weighting.
  2. Integrate multi-frame video averaging to cancel out single-frame camera noise.
  3. Expand dataset with real-world spectrophotometer product measurements under standard D65 light booths.

### Segment 5: Q&A Readiness (2 Minutes)
- Be ready to answer questions on CIEDE2000 math, MediaPipe performance, and dataset structure.
