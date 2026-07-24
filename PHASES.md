# Execution Phases & Implementation Roadmap — AI Foundation Shade Recommender

## Phase 1: Foundation & Baseline Analysis (Completed)
- [x] Analyze provided code framework (`app.py`, `utils/`, `dataset/`).
- [x] Inspect dataset `foundation_shades.csv` (777 foundation shades across 5 global brands).
- [x] Establish CIELAB color conversion pipeline (`rgb_to_lab`, `deltaE_ciede2000`).
- [x] Integrate MediaPipe FaceLandmarker task model (`face_landmarker.task`).

## Phase 2: Architectural Documentation Suite (Current Phase)
- [x] Formulate Product Requirements Document ([PROJECT_REQUIREMENTS.md](file:///d:/Projects/Droplogics%20Assessment/PROJECT_REQUIREMENTS.md)).
- [x] Formulate Technical Architecture & Mathematics ([ARCHITECTURE.md](file:///d:/Projects/Droplogics%20Assessment/ARCHITECTURE.md)).
- [x] Formulate Engineering & CV Rules ([RULES.md](file:///d:/Projects/Droplogics%20Assessment/RULES.md)).
- [x] Formulate Phase Execution Plan ([PHASES.md](file:///d:/Projects/Droplogics%20Assessment/PHASES.md)).
- [x] Formulate Design System Specification ([THEME.md](file:///d:/Projects/Droplogics%20Assessment/THEME.md)).
- [x] Formulate Project Context & Demo Pitch Script ([MEMORY.md](file:///d:/Projects/Droplogics%20Assessment/MEMORY.md)).

## Phase 3: CV Core & Color Science Enhancements
- [ ] Implement $25^{\text{th}}–75^{\text{th}}$ percentile outlier clipping on $L^*$ channel in `utils/skin_tone.py`.
- [ ] Implement region-weighted skin color aggregation (Forehead 35%, Jawline 35%, Cheeks 15% each).
- [ ] Implement Individual Typology Angle ($\text{ITA}^\circ$) calculation for skin tone classification.
- [ ] Refine CSV loading with UTF-8 character sanitization and brand filtering capabilities in `utils/shade_matching.py`.
- [ ] Refine confidence scoring & explainable natural language rationale generator in `utils/confidence.py`.

## Phase 4: Glassmorphic UI/UX Transformation
- [ ] Inject custom glassmorphic CSS styling into `app.py`.
- [ ] Add dual image acquisition modes: High-res file uploader and live webcam stream.
- [ ] Implement interactive brand & product line filtering dropdowns.
- [ ] Render side-by-side color swatches for skin RGB vs. top 3 matching foundation shades.
- [ ] Add interactive region overlay toggle for landmark mask visualization.
- [ ] Implement downloadable JSON analysis report generator.

## Phase 5: Verification, Benchmarking & Demo Preparation
- [ ] Execute automated unit tests across all utility functions.
- [ ] Test system across various lighting conditions, skin tones, and facial orientations.
- [ ] Finalize live demonstration script and slide deck outline (10–15 minute presentation).
