# System Architecture & Technical Specification — AI Foundation Shade Recommender

## 1. High-Level Architecture Overview

The system processes facial images through a multi-stage modular pipeline, converting raw pixel data into standardized color coordinates, filtering noise and artifacts, and executing perceptual shade matching against a curated 777-shade catalog.

```
+-----------------------------------------------------------------------------------+
|                                  INPUT STAGE                                      |
|            [ User Image Upload ]    or    [ Live Camera Capture ]                 |
+-----------------------------------------------------------------------------------+
                                         |
                                         v
+-----------------------------------------------------------------------------------+
|                               PREPROCESSING STAGE                                 |
|  * Blur Assessment (Laplacian Variance)                                          |
|  * Gray-World White Balance Color Normalization                                   |
|  * CLAHE Lightness Normalization (L* Channel in CIELAB)                           |
+-----------------------------------------------------------------------------------+
                                         |
                                         v
+-----------------------------------------------------------------------------------+
|                           COMPUTER VISION & REGION STAGE                          |
|  * MediaPipe FaceLandmarker (478 Dense 3D Landmarks)                              |
|  * Polygon Mask Extraction: Forehead, Left Cheek, Right Cheek, Jawline            |
|  * Exclusion Masking: Eyes, Eyebrows, Lips, Nostrils, Hairline                    |
+-----------------------------------------------------------------------------------+
                                         |
                                         v
+-----------------------------------------------------------------------------------+
|                             COLOR SCIENCE EXTRACTION                              |
|  * 25th - 75th Percentile Outlier Clipping (Lightness L*)                         |
|  * Region Weighting: Forehead (35%), Jawline (35%), Cheeks (15% each)             |
|  * RGB -> CIELAB Conversion (D65 Illuminant)                                      |
|  * Individual Typology Angle (ITA°) Computation                                   |
+-----------------------------------------------------------------------------------+
                                         |
                                         v
+-----------------------------------------------------------------------------------+
|                             MATCHING & REASONING ENGINE                           |
|  * Catalog Loader (777 Shades across 5 Brands with Encoding Clean-up)             |
|  * CIEDE2000 (Delta E 2000) Perceptual Distance Metric                            |
|  * Exponential Confidence Score Mapping                                           |
|  * Natural Language Reasoning Generator                                           |
+-----------------------------------------------------------------------------------+
                                         |
                                         v
+-----------------------------------------------------------------------------------+
|                               PRESENTATION STAGE                                  |
|  * Glassmorphic Streamlit UI Dashboard                                            |
|  * Interactive Swatches, Region Overlays, Metrics, and JSON Export                |
+-----------------------------------------------------------------------------------+
```

---

## 2. Mathematical Foundations & Color Science

### 2.1 Color Space Selection: Why CIELAB over RGB
Standard RGB color space is non-uniform and highly sensitive to display hardware and ambient illumination. The **CIELAB ($L^*a^*b^*$)** color space is perceptually uniform:
- **$L^*$ (Lightness):** Ranges from $0$ (Black) to $100$ (White).
- **$a^*$ (Green–Red axis):** Negative values indicate greenness; positive values indicate redness.
- **$b^*$ (Blue–Yellow axis):** Negative values indicate blueness; positive values indicate yellowness.

Conversion from sRGB to CIELAB assumes a standard D65 illuminant ($2^\circ$ observer).

### 2.2 Individual Typology Angle ($\text{ITA}^\circ$)
The Individual Typology Angle ($\text{ITA}^\circ$) objectively quantifies skin pigmentation independently of subjective naming conventions:
$$\text{ITA}^\circ = \left( \frac{\arctan\left( \frac{L^* - 50}{b^*} \right) \times 180}{\pi} \right)$$

#### Classification Scale:
- **Very Light:** $\text{ITA}^\circ > 55^\circ$
- **Light:** $41^\circ < \text{ITA}^\circ \le 55^\circ$
- **Intermediate:** $28^\circ < \text{ITA}^\circ \le 41^\circ$
- **Tan:** $10^\circ < \text{ITA}^\circ \le 28^\circ$
- **Brown:** $-30^\circ < \text{ITA}^\circ \le 10^\circ$
- **Dark:** $\text{ITA}^\circ \le -30^\circ$

### 2.3 Perceptual Color Difference: CIEDE2000 ($\Delta E_{00}$)
Simple Euclidean distance in LAB space ($\Delta E^*_{ab}$) fails to accurately reflect human sensitivity across chromaticity boundaries. We utilize **CIEDE2000 ($\Delta E_{00}$)**, which incorporates parametric factors for chroma ($\Delta C'$), hue ($\Delta H'$), and lightness ($\Delta L'$):

$$\Delta E_{00} = \sqrt{ \left(\frac{\Delta L'}{k_L S_L}\right)^2 + \left(\frac{\Delta C'}{k_C S_C}\right)^2 + \left(\frac{\Delta H'}{k_H S_H}\right)^2 + R_T \left(\frac{\Delta C'}{k_C S_C}\right) \left(\frac{\Delta H'}{k_H S_H}\right) }$$

Where $k_L = k_C = k_H = 1$ under standard conditions, and $R_T$ is the rotation factor addressing blue region non-linearities.

### 2.4 Confidence Scoring Formula
Distance $\Delta E_{00}$ is mapped into an intuitive percentage confidence score using an exponential decay function:

$$\text{Score}(\Delta E) = \exp\left( -\frac{\Delta E_{00}}{\tau} \right) \times 100\%$$

Where $\tau = 8.0$ represents the empirical scale factor.
- $\Delta E_{00} = 0.0 \implies \text{Confidence} = 100.0\%$
- $\Delta E_{00} = 2.0 \implies \text{Confidence} \approx 77.9\%$
- $\Delta E_{00} = 5.0 \implies \text{Confidence} \approx 53.5\%$

---

## 3. Facial Landmark & Skin Region Mapping

MediaPipe FaceLandmarker provides 478 3D landmark points. Key indices used for polygon mask extraction are detailed below:

```
                  (10) Forehead Top
            .--------------------------.
           /   [Forehead Region]        \
     (109) .----------------------------. (338)
          /  (Eye)        (Eye)          \
  (116)  .   Left          Right          . (345)
 Cheek  /    Cheek         Cheek           \ Cheek
       |   [116, 123,     [345, 352,        |
       |    147, ...]      376, ...]        |
        \                                  /
         '-------------  -----------------'
            (172)   Jawline   (365)
                      (152)
```

### Landmark Indices Table:
| Region Name | MediaPipe Landmark Indices | Purpose | Weight |
| :--- | :--- | :--- | :--- |
| **Forehead** | `[10, 338, 297, 332, 284, 251, 21, 54, 103, 67, 109]` | Baseline skin tone (unaffected by makeup) | **35%** |
| **Jawline** | `[172, 136, 150, 149, 176, 148, 152, 377, 400, 378, 379, 365, 397, 288]` | True undertone & neck transition match | **35%** |
| **Left Cheek** | `[116, 123, 147, 213, 192, 214, 212, 216, 206, 203, 129, 209, 126, 47]` | Facial center skin reference | **15%** |
| **Right Cheek**| `[345, 352, 376, 433, 416, 434, 432, 436, 426, 423, 358, 429, 355, 277]` | Facial center skin reference | **15%** |
| **Exclusions** | Left Eye, Right Eye, Left Brow, Right Brow, Lips | Removed from all regions | **0%** |

---

## 4. Dataset Architecture (`foundation_shades.csv`)

The catalog contains **777 foundation products** with the following schema:
- `brand` *(string)*: Manufacturer (e.g., MAC, Estée Lauder, L'Oréal, Fenty Beauty, Maybelline).
- `product` *(string)*: Product line name (e.g., "Fit Me Matte + Poreless Liquid Foundation").
- `specific` *(string)*: Specific shade code or number (e.g., "110.0").
- `description` *(string)*: Descriptive color title (e.g., "Porcelain 110").
- `hex` *(string)*: Hexadecimal color representation (e.g., `#FEEDDB`).

Upon catalog initialization:
1. Hex values are parsed and converted to RGB.
2. RGB is mapped to $L^*a^*b^*$ coordinates and cached in memory.
3. String encoding anomalies are sanitized (e.g., handling UTF-8 accents in `Estée Lauder` and `L'Oréal`).
