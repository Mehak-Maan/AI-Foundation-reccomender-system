from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from skimage.color import deltaE_ciede2000

from utils.color_conversion import hex_to_rgb, rgb_to_lab


def _clean_brand_name(raw_brand: str) -> str:
    """Normalize brand strings to clean UTF-8 titles regardless of CSV encoding glitches."""
    brand = str(raw_brand).strip()
    brand_lower = brand.lower()
    if "lauder" in brand_lower or "est" in brand_lower:
        return "Estée Lauder"
    if "or" in brand_lower and "l'" in brand_lower:
        return "L'Oréal"
    if "fenty" in brand_lower:
        return "FENTY BEAUTY by Rihanna"
    if "maybelline" in brand_lower:
        return "Maybelline"
    if "mac" in brand_lower:
        return "MAC"
    return brand


def load_shade_catalog(csv_path: Path) -> List[Dict]:
    """Load and sanitize foundation shade data from the CSV dataset."""
    try:
        df = pd.read_csv(csv_path, encoding="utf-8")
    except Exception:
        df = pd.read_csv(csv_path, encoding="latin1")

    shades = []
    for _, row in df.iterrows():
        hex_value = str(row.get("hex", "")).strip()
        if not hex_value or hex_value == "nan":
            continue

        brand = _clean_brand_name(row.get("brand", ""))
        product = str(row.get("product", "")).strip()
        specific = str(row.get("specific", "")).strip()
        if specific == "nan":
            specific = ""

        description = str(row.get("description", "")).strip()
        if description == "nan":
            description = ""

        try:
            rgb = hex_to_rgb(hex_value)
            lab = rgb_to_lab(rgb)
        except Exception:
            continue

        # Classify product undertone from catalog LAB b* value
        b_val = lab[2]
        if b_val > 12.0:
            undertone_class = "Warm"
        elif b_val < 3.0:
            undertone_class = "Cool"
        else:
            undertone_class = "Neutral"

        shades.append(
            {
                "brand": brand,
                "product": product,
                "specific": specific,
                "description": description,
                "hex": hex_value if hex_value.startswith("#") else f"#{hex_value}",
                "rgb": rgb,
                "lab": lab,
                "undertone": undertone_class,
            }
        )
    return shades


def _distance_lab(lab1: np.ndarray, lab2: np.ndarray) -> float:
    """Compute CIEDE2000 perceptual distance if available, otherwise Euclidean LAB."""
    try:
        return float(deltaE_ciede2000(lab1.reshape(1, 1, 3), lab2.reshape(1, 1, 3)))
    except Exception:
        return float(np.linalg.norm(lab1 - lab2))


def get_available_brands(catalog: List[Dict]) -> List[str]:
    """Return sorted unique list of brand names from the catalog."""
    brands = sorted(list({shade.get("brand", "") for shade in catalog if shade.get("brand")}))
    return ["All Brands"] + brands


def recommend_shades(
    skin_lab: np.ndarray,
    catalog: List[Dict],
    top_n: int = 3,
    selected_brand: Optional[str] = None,
    selected_product: Optional[str] = None,
    selected_undertone: Optional[str] = None,
) -> List[Dict]:
    """Recommend top N foundation shades based on CIEDE2000 color distance."""
    # Ensure all shades in catalog have undertone key even if retrieved from older Streamlit cache
    sanitized_catalog = []
    for s in catalog:
        item = {**s}
        if "undertone" not in item:
            b_val = item["lab"][2] if "lab" in item else 0.0
            item["undertone"] = "Warm" if b_val > 12.0 else ("Cool" if b_val < 3.0 else "Neutral")
        sanitized_catalog.append(item)

    filtered_catalog = sanitized_catalog
    if selected_brand and selected_brand != "All Brands":
        filtered_catalog = [s for s in filtered_catalog if s.get("brand") == selected_brand]

    if selected_product and selected_product != "All Products":
        filtered_catalog = [s for s in filtered_catalog if s.get("product") == selected_product]

    if selected_undertone and selected_undertone != "All Undertones":
        filtered_catalog = [s for s in filtered_catalog if s.get("undertone") == selected_undertone]

    if not filtered_catalog:
        filtered_catalog = sanitized_catalog

    recommendations = []
    for shade in filtered_catalog:
        distance = _distance_lab(skin_lab, shade["lab"])
        recommendations.append({**shade, "distance": distance})

    recommendations.sort(key=lambda x: x["distance"])
    return recommendations[:top_n]
