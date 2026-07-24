import math
from typing import Dict, Tuple

import numpy as np
from skimage import color as skcolor

# Region weights: forehead is most reliable (no beard, no makeup).
# Jawline weight reduced since male facial hair darkens that zone.
REGION_WEIGHTS = {
    "forehead": 0.50,
    "jawline": 0.15,
    "left_cheek": 0.175,
    "right_cheek": 0.175,
    "face": 0.0,
}


def rgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """Convert an RGB color array (0-255) to CIELAB (L*, a*, b*) space using D65 illuminant."""
    rgb_norm = np.clip(rgb.astype(np.float32) / 255.0, 0.0, 1.0)
    lab = skcolor.rgb2lab(rgb_norm.reshape(1, 1, 3))
    return lab[0, 0]


def lab_to_rgb(lab: np.ndarray) -> np.ndarray:
    """Convert CIELAB (L*, a*, b*) back to RGB array (0-255)."""
    lab_arr = lab.reshape(1, 1, 3).astype(np.float32)
    rgb_norm = skcolor.lab2rgb(lab_arr)[0, 0]
    rgb = np.clip(rgb_norm * 255.0, 0.0, 255.0)
    return rgb


def calculate_ita(L: float, b: float) -> float:
    """Calculate Individual Typology Angle (ITA degrees).
    
    ITA° = (arctan((L* - 50) / b*) * 180) / pi
    """
    b_val = b if abs(b) > 1e-5 else 1e-5
    ita_rad = math.atan2(L - 50.0, b_val)
    return float(math.degrees(ita_rad))


def classify_ita(ita: float) -> str:
    """Classify skin tone based on standard ITA physiological categories."""
    if ita > 55.0:
        return "Very Light"
    elif ita > 41.0:
        return "Light"
    elif ita > 28.0:
        return "Intermediate"
    elif ita > 10.0:
        return "Tan"
    elif ita > -30.0:
        return "Brown"
    else:
        return "Dark"


def average_skin_color(
    image_rgb: np.ndarray,
    masks: Dict[str, np.ndarray],
    lightness_offset: float = 0.0,
    undertone_offset: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Dict]]:
    """Compute robust weighted average RGB and LAB of skin regions using percentile clipping.
    
    Args:
        image_rgb: Input image in RGB channel order (height, width, 3).
        masks: Dictionary of region boolean masks.
        lightness_offset: Manual/Auto adjustment for camera exposure (-20.0 to +20.0 on L*).
        undertone_offset: Manual/Auto adjustment for undertone bias (-15.0 to +15.0 on b*).
    """
    region_stats = {}
    weighted_rgb_sum = np.zeros(3, dtype=np.float64)
    total_weight = 0.0

    for region_name, weight in REGION_WEIGHTS.items():
        if weight <= 0.0:
            continue
        mask = masks.get(region_name)
        if mask is None:
            continue

        ys, xs = np.where(mask > 0)
        if len(xs) < 10:
            continue

        # Extract RGB pixels for region
        region_pixels_rgb = image_rgb[ys, xs].astype(np.float32)

        # 25th-75th percentile clipping on Lightness L* to remove shiny highlights and dark shadows
        pixels_norm = (region_pixels_rgb / 255.0).reshape(-1, 1, 3)
        region_labs = skcolor.rgb2lab(pixels_norm).reshape(-1, 3)
        L_vals = region_labs[:, 0]

        # Tighter 30-70 clipping: removes very dark acne scars & bright highlights
        p30, p70 = np.percentile(L_vals, [30, 70])
        valid_indices = np.where((L_vals >= p30) & (L_vals <= p70))[0]

        if len(valid_indices) > 0:
            filtered_rgb = region_pixels_rgb[valid_indices]
        else:
            filtered_rgb = region_pixels_rgb

        # Use median for robust color estimation
        region_median_rgb = np.median(filtered_rgb, axis=0)
        weighted_rgb_sum += region_median_rgb * weight
        total_weight += weight

        region_stats[region_name] = {
            "pixel_count": int(len(xs)),
            "mean_rgb": region_median_rgb,
            "weight": weight,
        }

    if total_weight < 1e-4:
        face_mask = masks.get("face")
        if face_mask is not None:
            ys, xs = np.where(face_mask > 0)
            if len(xs) > 0:
                face_pixels_rgb = image_rgb[ys, xs].astype(np.float32)
                average_rgb = np.median(face_pixels_rgb, axis=0)
                average_lab = rgb_to_lab(average_rgb)
                return average_rgb, average_lab, {"face": {"pixel_count": len(xs), "mean_rgb": average_rgb, "weight": 1.0}}
        raise ValueError("No valid skin region pixels found.")

    raw_rgb = weighted_rgb_sum / total_weight
    raw_lab = rgb_to_lab(raw_rgb)

    # Apply exposure & undertone offsets if specified
    adjusted_lab = raw_lab.copy()
    adjusted_lab[0] = np.clip(adjusted_lab[0] + lightness_offset, 10.0, 95.0)  # L*
    adjusted_lab[2] = np.clip(adjusted_lab[2] + undertone_offset, -20.0, 50.0) # b*

    # Re-derive RGB from adjusted LAB
    final_rgb = lab_to_rgb(adjusted_lab)

    return final_rgb, adjusted_lab, region_stats


def describe_skin_tone(lab: np.ndarray) -> str:
    """Return a detailed scientific description of skin tone including ITA and undertones."""
    L, a, b = lab
    ita = calculate_ita(L, b)
    ita_class = classify_ita(ita)

    if b > 12.0:
        undertone = "Warm (Golden/Yellow)"
    elif b < 3.0:
        undertone = "Cool (Pink/Rosy)"
    else:
        undertone = "Neutral"

    return f"{ita_class} skin (ITA°: {ita:.1f}°) with {undertone} undertones"
