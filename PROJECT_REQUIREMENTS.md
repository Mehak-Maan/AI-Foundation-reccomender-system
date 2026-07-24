# Product Requirements Document (PRD) — AI Foundation Shade Recommender

## 1. Project Overview
- **Project Name:** AI Foundation Shade Recommender
- **Objective:** Build an intelligent computer vision solution that analyzes facial skin tones from an input image and accurately recommends the top 3 foundation shades from a catalog of 777 real-world product shades.
- **Target Audience:** Technical Assessors, Machine Learning Engineers, Computer Vision Evaluators, and End Users seeking accurate cosmetic matching.

---

## 2. Problem Statement
Finding the correct foundation shade is inherently complex due to:
1. **Color Perception Non-Linearity:** Human eyes perceive skin undertones differently under varying color temperatures.
2. **Lighting & Shadows:** Ambient lighting casts warm/cool color tones, while facial contours introduce specular highlights and deep shadows.
3. **Existing Makeup Interference:** Products like blush, contour, or previous foundation alter natural skin pigments, primarily on the cheeks.
4. **Lack of Standardization:** Foundation shade naming across brands is arbitrary (e.g., "Warm Beige" in Brand A vs. Brand B).

---

## 3. Functional Requirements

### FR-1: Image Acquisition & Quality Preprocessing
- **FR-1.1:** Accept JPEG, JPG, and PNG images via file upload or live camera capture.
- **FR-1.2:** Perform blur detection using Laplacian variance (threshold $\ge 100.0$) and notify users if the image is too blurry.
- **FR-1.3:** Apply Gray-World White Balance normalization to minimize ambient lighting color temperature shifts.
- **FR-1.4:** Apply Contrast Limited Adaptive Histogram Equalization (CLAHE) on the $L^*$ channel in CIELAB space.

### FR-2: Facial Detection & Multi-Region Segmentation
- **FR-2.1:** Detect faces automatically using MediaPipe FaceLandmarker (478 dense 3D landmarks).
- **FR-2.2:** Support multi-face detection, automatically isolating the primary (largest bounding box area) face.
- **FR-2.3:** Segment four primary skin regions using exact landmark polygon masks:
  - **Forehead**
  - **Left Cheek**
  - **Right Cheek**
  - **Jawline**
- **FR-2.4:** Automatically exclude non-skin facial elements: eyes, eyebrows, lips, nostrils, and hairline.

### FR-3: Skin Color Extraction & Normalization
- **FR-3.1:** Apply $25^{\text{th}}–75^{\text{th}}$ percentile clipping on pixel lightness values ($L^*$) per region to eliminate oily specular highlights and harsh shadows.
- **FR-3.2:** Perform region-weighted color aggregation:
  - **Forehead:** 35% weight
  - **Jawline:** 35% weight
  - **Left Cheek:** 15% weight
  - **Right Cheek:** 15% weight
- **FR-3.3:** Calculate the Individual Typology Angle ($\text{ITA}^\circ$) to classify skin into standard physiological categories (Very Light, Light, Intermediate, Tan, Brown, Dark).

### FR-4: Perceptual Shade Matching & Recommendation
- **FR-4.1:** Search against a catalog of 777 authentic foundation shades spanning 5 top global brands (MAC, Estée Lauder, L'Oréal, Fenty Beauty, Maybelline).
- **FR-4.2:** Compute color differences using the industry-standard **CIEDE2000 ($\Delta E_{00}$)** color difference formula.
- **FR-4.3:** Return the **Top 3** closest shade recommendations.
- **FR-4.4:** Provide interactive filtering by **Brand** (Global Multi-Brand vs. Single Brand) and **Product Line**.

### FR-5: Confidence Scoring & Explainable AI Rationale
- **FR-5.1:** Compute a confidence score percentage using exponential distance decay:
  $$\text{Confidence} = \text{clip}\left(e^{-\Delta E / 8.0} \times 100\%, 0.0, 100.0\right)$$
- **FR-5.2:** Generate human-readable explanations covering tone classification, undertone alignment (Warm/Cool/Neutral), perceptual match quality rating, and cheek makeup mitigation rationale.

### FR-6: User Interface & Experience (UI/UX)
- **FR-6.1:** Modern dark-mode aesthetic with custom glassmorphism styling.
- **FR-6.2:** Interactive region overlay toggle to inspect detected landmark regions visually.
- **FR-6.3:** Side-by-side color comparison swatches between sampled skin RGB and candidate shade Hex values.
- **FR-6.4:** JSON report export functionality for technical evaluation.

---

## 4. Non-Functional Requirements
- **NFR-1 (Performance):** Complete complete end-to-end analysis and shade recommendation in under 1.5 seconds on standard CPU hardware.
- **NFR-2 (Robustness):** Handle lighting variations, shadows, and mild cheek makeup without crashing or yielding invalid color spaces.
- **NFR-3 (Accuracy):** Produce perceptual color differences ($\Delta E_{00} \le 3.0$) for optimal visual shade alignment.
- **NFR-4 (Portability):** Run locally on Windows, macOS, and Linux without requiring GPU acceleration.

---

## 5. Success Criteria & Verification
| Metric | Target | Evaluation Method |
| :--- | :--- | :--- |
| **Face Detection Rate** | $\ge 98\%$ on clear facial portraits | MediaPipe Benchmark Test |
| **Color Distance Metric** | $\text{CIEDE2000 } (\Delta E_{00})$ | Scikit-Image Colorimetry |
| **Execution Latency** | $< 1.5 \text{ seconds}$ | Internal Performance Profiler |
| **User Experience Score** | High-end visual appeal | Live Demonstration Review |
