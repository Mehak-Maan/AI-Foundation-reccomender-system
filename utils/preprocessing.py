from typing import Tuple

import cv2
import numpy as np


def apply_color_constancy(image_bgr: np.ndarray, p: int = 5) -> np.ndarray:
    """
    Shades of Gray color constancy (Minkowski p-norm).
    Estimates the scene illuminant and corrects the image lighting automatically.
    """
    img_float = image_bgr.astype(np.float32)
    
    # Calculate the p-norm for each channel (B, G, R)
    illuminant = np.power(np.mean(np.power(img_float, p), axis=(0, 1)), 1.0 / p)
    
    # Normalize the illuminant to preserve overall brightness
    mean_illum = np.mean(illuminant) + 1e-6
    illuminant = illuminant / mean_illum
    
    # Correct the image by removing the color cast
    corrected_img = np.zeros_like(img_float)
    for c in range(3):
        corrected_img[:, :, c] = img_float[:, :, c] / (illuminant[c] + 1e-6)
        
    return np.clip(corrected_img, 0, 255).astype(np.uint8)


def preprocess_image(image_bgr: np.ndarray, use_constancy: bool = False) -> Tuple[np.ndarray, np.ndarray]:
    """
    Preprocess image for face landmark detection and true skin color sampling.
    Applies noise reduction without altering absolute color values.
    """
    if image_bgr is None or image_bgr.size == 0:
        raise ValueError("Invalid image input.")

    if use_constancy:
        image_bgr = apply_color_constancy(image_bgr, p=5)

    # Convert BGR to RGB
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

    # Apply mild bilateral filter to reduce camera noise while preserving sharp skin edges
    denoised_rgb = cv2.bilateralFilter(image_rgb, d=5, sigmaColor=35, sigmaSpace=35)

    # Reconvert clean RGB to BGR for OpenCV display
    clean_bgr = cv2.cvtColor(denoised_rgb, cv2.COLOR_RGB2BGR)

    return denoised_rgb, clean_bgr


def is_blurry(image: np.ndarray, threshold: float = 100.0) -> bool:
    """Detect if the image is too blurry for reliable face landmark detection."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
    variance = cv2.Laplacian(gray, cv2.CV_64F).var()
    return variance < threshold


def check_brightness(image: np.ndarray) -> str:
    """Check if the image is too dark, overexposed, or has good lighting."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
    mean_val = np.mean(gray)
    if mean_val < 50.0:
        return "dark"
    elif mean_val > 220.0:
        return "overexposed"
    return "good"
