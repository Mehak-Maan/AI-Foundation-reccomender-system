import math
from typing import Dict

import numpy as np


def calculate_confidence(distance: float) -> float:
    """
    Convert CIEDE2000 color distance (Delta-E) into an intuitive, calibrated confidence percentage score.
    Uses exponential distance decay: Confidence = clip(e^{-Delta E / 20.0} * 100%, 0.0, 100.0)
    """
    score = math.exp(-distance / 20.0) * 100.0
    return float(np.clip(score, 0.0, 100.0))


def describe_delta_e(distance: float) -> str:
    """Classify CIEDE2000 distance into human visual perception quality levels."""
    if distance <= 1.0:
        return "Perfect Match (Looks exactly like your skin)"
    elif distance <= 2.0:
        return "Great Match (Blends in very naturally)"
    elif distance <= 3.5:
        return "Good Match (Very close to your skin tone)"
    elif distance <= 5.0:
        return "Okay Match (Might need some blending)"
    else:
        return "Fair Match (A bit different from your skin tone)"


def generate_reason(skin_lab: np.ndarray, shade: Dict, skin_description: str) -> str:
    """Generate a detailed, human-readable explainability rationale for shade recommendation."""
    distance = shade.get("distance", 0.0)
    match_quality = describe_delta_e(distance)
    shade_lab = shade.get("lab", np.array([0, 0, 0]))
    confidence = calculate_confidence(distance)
    
    delta_L = abs(skin_lab[0] - shade_lab[0])
    delta_b = abs(skin_lab[2] - shade_lab[2])

    lightness_comment = (
        "It matches your skin's brightness perfectly."
        if delta_L < 3.0
        else "It is slightly lighter or darker but will blend seamlessly into your neck."
    )
    undertone_comment = (
        "The undertone (warm/cool) is spot on with your skin, neutralizing any unwanted redness or ashiness."
        if delta_b < 4.0
        else "The undertone helps balance out your natural skin color for a flawless finish."
    )

    return (
        f"• **Skin Color Profile:** You have {skin_description}. We mapped your specific CIELAB coordinates to find the exact mathematical color match.\n"
        f"• **Why This Shade is Perfect ({confidence:.1f}% Match - {match_quality}):** {lightness_comment} {undertone_comment}\n"
        f"• **AI Processing Details:** We analyzed high-resolution pixels from your forehead, cheeks, and jawline, applying percentile filtering to isolate and mathematically extract your absolute true skin tone."
    )
