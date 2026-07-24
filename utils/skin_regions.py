from typing import Dict

import cv2
import numpy as np

REGION_INDEX_MAP = {
    "forehead": [10, 338, 297, 332, 284, 251, 21, 54, 103, 67, 109],
    "left_cheek": [116, 123, 147, 213, 192, 214, 212, 216, 206, 203, 129, 209, 126, 47],
    "right_cheek": [345, 352, 376, 433, 416, 434, 432, 436, 426, 423, 358, 429, 355, 277],
    "jawline": [172, 136, 150, 149, 176, 148, 152, 377, 400, 378, 379, 365, 397, 288],
}

EXCLUDE_INDEX_MAP = {
    "left_eye": [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246],
    "right_eye": [263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466],
    "left_eyebrow": [55, 65, 52, 53, 46, 70, 63, 105, 66, 107],
    "right_eyebrow": [285, 295, 282, 283, 276, 300, 293, 334, 296, 336],
    "lips": [78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 415, 310, 311, 312, 13, 82, 81, 80],
}


def _create_polygon_mask(image_shape: tuple, points: np.ndarray, indices: list) -> np.ndarray:
    mask = np.zeros(image_shape[:2], dtype=np.uint8)
    polygon = np.array([points[idx] for idx in indices], dtype=np.int32)
    cv2.fillPoly(mask, [polygon], 255)
    return mask


def _build_exclusion_mask(image_shape: tuple, points: np.ndarray) -> np.ndarray:
    mask = np.zeros(image_shape[:2], dtype=np.uint8)
    for indices in EXCLUDE_INDEX_MAP.values():
        polygon = np.array([points[idx] for idx in indices], dtype=np.int32)
        cv2.fillPoly(mask, [polygon], 255)
    return mask


def extract_skin_regions(image: np.ndarray, landmarks: np.ndarray) -> Dict[str, np.ndarray]:
    """Extract forehead, cheeks, jawline and face masks from landmarks."""
    masks = {}
    exclusion_mask = _build_exclusion_mask(image.shape, landmarks)
    for region_name, indices in REGION_INDEX_MAP.items():
        region_mask = _create_polygon_mask(image.shape, landmarks, indices)
        region_mask = cv2.bitwise_and(region_mask, cv2.bitwise_not(exclusion_mask))
        masks[region_name] = region_mask

    face_hull = cv2.convexHull(landmarks.astype(np.int32))
    face_mask = np.zeros(image.shape[:2], dtype=np.uint8)
    if face_hull.size > 0:
        face_hull = face_hull.reshape(-1, 2)
        cv2.fillPoly(face_mask, [face_hull], 255)
    face_mask = cv2.bitwise_and(face_mask, cv2.bitwise_not(exclusion_mask))
    masks["face"] = face_mask

    return masks
