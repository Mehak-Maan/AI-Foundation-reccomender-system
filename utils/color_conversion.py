from typing import Tuple

import numpy as np
from skimage import color as skcolor


def hex_to_rgb(hex_value: str) -> Tuple[int, int, int]:
    """Convert a hex color string to RGB values."""
    hex_value = hex_value.lstrip("#")
    return tuple(int(hex_value[i:i + 2], 16) for i in (0, 2, 4))


def rgb_to_lab(rgb: Tuple[int, int, int]) -> np.ndarray:
    """Convert an RGB tuple to LAB space."""
    rgb_arr = np.array(rgb, dtype=np.float32).reshape(1, 1, 3) / 255.0
    lab = skcolor.rgb2lab(rgb_arr)
    return lab[0, 0]


def rgb_array_to_lab(rgb: np.ndarray) -> np.ndarray:
    """Convert an RGB NumPy array to LAB values."""
    rgb_arr = rgb.reshape(1, 1, 3).astype(np.float32) / 255.0
    lab = skcolor.rgb2lab(rgb_arr)
    return lab[0, 0]
