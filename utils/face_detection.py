from pathlib import Path
from typing import Dict, Optional, Tuple

import cv2
import mediapipe as mp
import numpy as np


def detect_face(image: np.ndarray, max_faces: int = 2) -> Optional[Dict]:
    """Detect faces using MediaPipe FaceMesh solutions API (robust across all OS & Anaconda environments)."""
    if image is None or image.size == 0:
        return None

    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    h, w = image.shape[:2]

    # Primary Method: MediaPipe FaceMesh Solutions API
    try:
        mp_face_mesh = mp.solutions.face_mesh
        with mp_face_mesh.FaceMesh(
            static_image_mode=True,
            max_num_faces=max_faces,
            refine_landmarks=True,
            min_detection_confidence=0.5,
        ) as face_mesh:
            results = face_mesh.process(rgb)

        if not results.multi_face_landmarks:
            return None

        faces = []
        for face_landmarks in results.multi_face_landmarks:
            points = np.array(
                [[lm.x * w, lm.y * h] for lm in face_landmarks.landmark],
                dtype=np.float32,
            )
            xmin = int(points[:, 0].min())
            xmax = int(points[:, 0].max())
            ymin = int(points[:, 1].min())
            ymax = int(points[:, 1].max())
            faces.append(
                {
                    "landmarks": points,
                    "bbox": (xmin, ymin, xmax, ymax),
                    "area": (xmax - xmin) * (ymax - ymin),
                }
            )

        faces.sort(key=lambda item: item["area"], reverse=True)
        selected_face = faces[0]
        return {
            "landmarks": selected_face["landmarks"],
            "bbox": selected_face["bbox"],
            "face_count": len(faces),
        }
    except Exception as err:
        print(f"[FaceDetection Warning] MediaPipe FaceMesh error: {err}")
        return None


def extract_landmark_points(landmarks: np.ndarray, shape: Tuple[int, int, int]) -> np.ndarray:
    """Return landmark coordinates formatted as (N, 2) NumPy array."""
    return landmarks.reshape(-1, 2)

def crop_to_face(image: np.ndarray, face_data: Dict, padding: float = 0.5) -> Tuple[np.ndarray, Dict]:
    """Crop the image around the face with padding and adjust landmarks."""
    h, w = image.shape[:2]
    xmin, ymin, xmax, ymax = face_data["bbox"]
    
    face_w = xmax - xmin
    face_h = ymax - ymin
    
    # Calculate padding
    pad_w = int(face_w * padding)
    pad_h = int(face_h * padding)
    
    # Determine new square crop boundaries
    cx = xmin + face_w // 2
    cy = ymin + face_h // 2
    
    crop_size = max(face_w + pad_w * 2, face_h + pad_h * 2)
    half_size = crop_size // 2
    
    new_xmin = max(0, cx - half_size)
    new_ymin = max(0, cy - half_size)
    new_xmax = min(w, cx + half_size)
    new_ymax = min(h, cy + half_size)
    
    cropped_image = image[new_ymin:new_ymax, new_xmin:new_xmax].copy()
    
    # Shift landmarks to the new cropped coordinate space
    shifted_landmarks = face_data["landmarks"].copy()
    shifted_landmarks[:, 0] -= new_xmin
    shifted_landmarks[:, 1] -= new_ymin
    
    new_face_data = {
        "landmarks": shifted_landmarks,
        "bbox": (
            xmin - new_xmin,
            ymin - new_ymin,
            xmax - new_xmin,
            ymax - new_ymin
        ),
        "face_count": face_data["face_count"],
        "face_w": face_w, # Add width for validation
        "face_h": face_h,
        "orig_w": w,
        "orig_h": h,
    }
    return cropped_image, new_face_data
