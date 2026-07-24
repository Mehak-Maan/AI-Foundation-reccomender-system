from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np


def draw_region_overlay(
    image: np.ndarray, masks: Dict[str, np.ndarray], show_regions: Optional[List[str]] = None
) -> np.ndarray:
    """Draw vibrant, color-coded region overlays on the facial image."""
    overlay = image.copy()
    colors = {
        "forehead": (255, 140, 0),    # Vivid Orange/Gold (BGR)
        "left_cheek": (0, 220, 100),   # Emerald Green
        "right_cheek": (0, 200, 255),  # Cyan
        "jawline": (220, 50, 250),    # Neon Pink/Purple
    }

    active_regions = show_regions if show_regions else list(colors.keys())

    for region_name, mask in masks.items():
        if region_name not in active_regions or mask is None:
            continue
        color = colors.get(region_name, (255, 255, 255))
        overlay[mask > 0] = color

    blended = cv2.addWeighted(overlay, 0.40, image, 0.60, 0)
    return blended


def make_color_swatch(rgb: np.ndarray, width: int = 200, height: int = 80) -> np.ndarray:
    """Create a clean rectangular color swatch image for display."""
    swatch = np.zeros((height, width, 3), dtype=np.uint8)
    bgr = (int(rgb[2]), int(rgb[1]), int(rgb[0]))
    swatch[:, :] = bgr
    cv2.rectangle(swatch, (0, 0), (width - 1, height - 1), (200, 200, 200), 2)
    return swatch


def apply_virtual_foundation(
    image_bgr: np.ndarray,
    masks: Dict[str, np.ndarray],
    shade_rgb: Tuple[int, int, int],
    coverage_alpha: float = 0.45,
) -> np.ndarray:
    """
    Digitally apply foundation shade onto facial skin regions while preserving natural skin texture & lighting contours.
    
    Args:
        image_bgr: Original image BGR array.
        masks: Dictionary containing 'face' or individual region masks.
        shade_rgb: Target foundation shade RGB tuple (R, G, B).
        coverage_alpha: Blend opacity (0.20 = Sheer, 0.45 = Medium, 0.70 = Full Coverage).
    """
    result = image_bgr.copy().astype(np.float32)
    
    # Target shade in BGR format
    shade_bgr = np.array([shade_rgb[2], shade_rgb[1], shade_rgb[0]], dtype=np.uint8)
    shade_lab_pixel = cv2.cvtColor(shade_bgr.reshape(1, 1, 3), cv2.COLOR_BGR2LAB)[0, 0].astype(np.float32)

    # Use combined skin regions (forehead, cheeks, jawline)
    combined_mask = np.zeros(image_bgr.shape[:2], dtype=np.uint8)
    for reg_name in ["forehead", "left_cheek", "right_cheek", "jawline", "face"]:
        m = masks.get(reg_name)
        if m is not None:
            combined_mask = cv2.bitwise_or(combined_mask, m)

    mask_indices = np.where(combined_mask > 0)
    if len(mask_indices[0]) == 0:
        return image_bgr

    # Convert the whole image to LAB for proper color blending
    lab_image = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    original_lab_pixels = lab_image[mask_indices]

    # Blend a* and b* (color/chroma) strongly based on coverage
    # Blend L* (lightness) less strongly to preserve natural 3D shadows and highlights
    blended_lab = original_lab_pixels.copy()
    
    # L channel (preserve 3D texture, only shift slightly)
    l_alpha = coverage_alpha * 0.6
    blended_lab[:, 0] = (1.0 - l_alpha) * original_lab_pixels[:, 0] + l_alpha * shade_lab_pixel[0]
    
    # a and b channels (color)
    blended_lab[:, 1] = (1.0 - coverage_alpha) * original_lab_pixels[:, 1] + coverage_alpha * shade_lab_pixel[1]
    blended_lab[:, 2] = (1.0 - coverage_alpha) * original_lab_pixels[:, 2] + coverage_alpha * shade_lab_pixel[2]
    
    lab_image[mask_indices] = np.clip(blended_lab, 0, 255)
    
    # Convert back to BGR
    result = cv2.cvtColor(lab_image.astype(np.uint8), cv2.COLOR_LAB2BGR)

    return result.astype(np.uint8)
