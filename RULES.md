# Engineering Rules & Guidelines — AI Foundation Shade Recommender

## 1. Computer Vision & Preprocessing Rules
- **CR-1 (No Raw RGB Comparison):** Never compute Euclidean distance directly on raw RGB pixel values for shade matching. Always convert image pixels and catalog hexadecimal colors to CIELAB ($L^*a^*b^*$) space.
- **CR-2 (Percentile Filtering):** Always filter pixel values using $25^{\text{th}}–75^{\text{th}}$ percentile clipping before computing region mean/median to strip highlights and shadows.
- **CR-3 (Region Weighting Constraint):** Never rely solely on cheek skin regions. Forehead and jawline regions MUST represent at least 70% of total aggregated skin color weight.
- **CR-4 (Model Isolation):** MediaPipe tasks and models must be checked and loaded locally with cached fallback paths to prevent live demo failure due to network dropouts.

---

## 2. Data & Catalog Processing Rules
- **DR-1 (Encoding Safety):** Read CSV datasets using explicit UTF-8 encoding handling with replacement fallbacks to guarantee proper parsing of special characters (e.g., `Estée Lauder`, `L'Oréal`).
- **DR-2 (Hex Normalization):** Validate all hexadecimal color values to ensure they contain 6 valid hex characters preceding optional `#` prefixes. Ignore malformed or blank hex rows gracefully.
- **DR-3 (Immutable Pre-computation):** Pre-calculate CIELAB values for all catalog shades upon app launch to prevent redundant color space transformations during user evaluation turns.

---

## 3. Code Quality & Performance Rules
- **QR-1 (Type Annotation):** All public Python functions and utility methods MUST include explicit type hints (`typing.Dict`, `typing.List`, `np.ndarray`, etc.).
- **QR-2 (Error Handling & Boundaries):** Wrap image decoding, landmark detection, and matrix operations in explicit exception blocks. Return graceful user messages rather than unhandled tracebacks.
- **QR-3 (No Silent Swallowing of Errors):** Log exact stack traces in debug logs whenever fallback mechanisms are triggered.

---

## 4. UI/UX Rules
- **UR-1 (No Synthetic Placeholders):** Render true live color swatches generated dynamically from exact RGB/Hex matrices.
- **UR-2 (Glassmorphism Visual Integrity):** Maintain contrast ratio standards ($\ge 4.5:1$) for dark-mode text against translucent glassmorphic card elements.
- **UR-3 (Interactive Transparency):** Always provide a clear visual overlay showing detected landmark masks so evaluators can inspect segmentation boundaries.
