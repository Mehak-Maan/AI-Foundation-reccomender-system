# Implementation Plan - AI Foundation Shade Recommender Assessment

## Overview
This document presents the overall strategy, technical approach, dataset evaluation, documentation design, and UI/UX transformation plan for the **AI Foundation Shade Recommender** assessment.

---

## Technical & Dataset Analysis

### 1. Dataset Evaluation (`dataset/foundation_shades.csv`)
- **Total Records:** 777 real-world foundation shades.
- **Brand Breakdown:**
  - **MAC**: 185 shades
  - **Estée Lauder**: 160 shades
  - **L'Oréal**: 153 shades
  - **FENTY BEAUTY by Rihanna**: 150 shades
  - **Maybelline**: 129 shades
- **Evaluation Recommendation:**
  - **Is using all brands correct?** **YES!** Using all 5 brands provides a rich, real-world catalog of 777 shades.
  - **Brand Strategy:** Implement a dual-mode recommendation system:
    1. **Global Search (All Brands):** Recommends the absolute best matching shades across all 777 products.
    2. **Brand Filter (Single Brand / Product Line):** Allows the user to select their preferred brand or line (e.g., Fenty Beauty or MAC) for targeted shopping.
  - **Data Sanitization:** Clean character encoding (`Estée Lauder`, `L'Oréal`) and sanitize missing text fields.

### 2. Computer Vision & Color Science Pipeline
- **Face & Region Detection:** MediaPipe FaceLandmarker (478 dense 3D landmarks) extracts 4 clean skin zones: Forehead, Left Cheek, Right Cheek, Jawline. Excludes eyes, brows, lips, nostrils, and hair edges.
- **Robust Preprocessing & Lighting Corrections:**
  - Gray-World white balancing for ambient color cast reduction.
  - CLAHE lightness normalization in LAB space.
  - 25th–75th percentile outlier clipping on $L^*$ to remove shiny highlights and harsh shadows.
  - Region-weighted aggregation: Forehead (35%), Jawline (35%), Left Cheek (15%), Right Cheek (15%) to minimize the impact of blush/makeup.
- **Color Metric & Match Precision:** CIEDE2000 ($\Delta E_{00}$) color difference formula, the international standard in colorimetry.
- **Confidence Scoring & Explainability:** Exponential decay mapping ($\text{Confidence} = e^{-\Delta E / 8.0} \times 100\%$) paired with human-readable rationale (Undertone match, Lightness index, Individual region breakdown).

---

## User Review Required

> [!IMPORTANT]
> **Dataset & Brand Strategy:** We will utilize all 777 shades from 5 major brands with an interactive brand filter in the UI. This provides maximum versatility for testing and live demonstration.

> [!NOTE]
> **Documentation Suite:** We will generate 6 structured markdown architecture/project documents in the root directory:
> 1. `PROJECT_REQUIREMENTS.md`
> 2. `ARCHITECTURE.md`
> 3. `RULES.md`
> 4. `PHASES.md`
> 5. `THEME.md`
> 6. `MEMORY.md`

---

## Proposed Changes

### Documentation Component
Create comprehensive, professional documentation files detailing every aspect of the project:

#### [NEW] [PROJECT_REQUIREMENTS.md](file:///d:/Projects/Droplogics%20Assessment/PROJECT_REQUIREMENTS.md)
Detailed Product Requirements Document covering objectives, functional requirements, technical specifications, edge cases, and compliance criteria.

#### [NEW] [ARCHITECTURE.md](file:///d:/Projects/Droplogics%20Assessment/ARCHITECTURE.md)
Full system architectural design, color science mathematics ($\text{CIELAB}$, $\text{CIEDE2000}$, Individual Typology Angle $\text{ITA}^\circ$), pipeline diagrams, and MediaPipe landmark mapping specifications.

#### [NEW] [RULES.md](file:///d:/Projects/Droplogics%20Assessment/RULES.md)
Engineering standards, code quality guidelines, color processing constraints, safety boundaries, and error handling rules.

#### [NEW] [PHASES.md](file:///d:/Projects/Droplogics%20Assessment/PHASES.md)
Multi-phase development roadmap from baseline research to live demo readiness and future production scalability.

#### [NEW] [THEME.md](file:///d:/Projects/Droplogics%20Assessment/THEME.md)
Design system specification detailing luxury cosmetics dark-mode color palettes, typography, glassmorphic UI components, dynamic micro-interactions, and visual guidelines.

#### [NEW] [MEMORY.md](file:///d:/Projects/Droplogics%20Assessment/MEMORY.md)
Project decision record, benchmark metrics, live demonstration pitch script (10–15 minute walkthrough guide), and technical Q&A preparation.

---

### Application & Algorithm Core Component

#### [MODIFY] [app.py](file:///d:/Projects/Droplogics%20Assessment/app.py)
Transform the Streamlit interface into a modern, high-end, responsive web dashboard with:
- Glassmorphic luxury aesthetic (custom CSS injections).
- Dual input mode: Live Webcam capture & High-res image upload.
- Interactive Brand & Undertone filter options.
- Dynamic region visualization with toggleable region overlays.
- Side-by-side color comparison swatches.
- Detailed metrics breakdown ($\text{LAB}$, $\text{RGB}$, $\text{ITA}^\circ$ skin tone classification).
- Top 3 recommendation cards with confidence progress bars, Delta-E metrics, and detailed reasoning.
- Downloadable JSON analysis report.

#### [MODIFY] [utils/skin_tone.py](file:///d:/Projects/Droplogics%20Assessment/utils/skin_tone.py)
Enhance skin color extraction with 25th-75th percentile outlier clipping and region-weighted blending (Forehead/Jawline > Cheeks). Compute Individual Typology Angle ($\text{ITA}^\circ$) for precise skin tone classification.

#### [MODIFY] [utils/shade_matching.py](file:///d:/Projects/Droplogics%20Assessment/utils/shade_matching.py)
Enhance CSV loading with UTF-8 encoding fixes, brand filtering, undertone matching scores, and robust fallback handling.

#### [MODIFY] [utils/confidence.py](file:///d:/Projects/Droplogics%20Assessment/utils/confidence.py)
Provide multi-factor reasoning explaining lightness match, undertone alignment, Delta-E perceptual match quality, and makeup compensation logic.

---

## Verification Plan

### Automated Verification
1. Run Python unit check on `shade_matching.py`, `skin_tone.py`, `face_detection.py`, and `preprocessing.py` to ensure zero errors and correct output formats.
2. Verify dataset parsing with all 777 records across 5 brands.

### Manual & UI Verification
1. Launch Streamlit dashboard (`streamlit run app.py`).
2. Test skin detection, region masking, and shade matching across sample images.
3. Validate UI aesthetics, responsive layout, swatch rendering, brand filters, and report generation.
