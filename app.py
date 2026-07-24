import json
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np
import streamlit as st

from utils.color_conversion import rgb_to_lab
from utils.confidence import calculate_confidence, generate_reason, describe_delta_e
from utils.face_detection import detect_face, extract_landmark_points
import time
from utils.preprocessing import is_blurry, preprocess_image, check_brightness
from utils.shade_matching import get_available_brands, load_shade_catalog, recommend_shades
from utils.skin_regions import extract_skin_regions
from utils.skin_tone import average_skin_color, calculate_ita, describe_skin_tone
from utils.visualization import draw_region_overlay, apply_virtual_foundation

DATASET_PATH = Path(__file__).parent / "dataset" / "foundation_shades.csv"


@st.cache_data(show_spinner=False)
def get_shade_catalog() -> List[Dict]:
    return load_shade_catalog(DATASET_PATH)


def read_image_from_bytes(image_bytes: bytes) -> np.ndarray:
    image_array = np.asarray(bytearray(image_bytes), dtype=np.uint8)
    image_bgr = cv2.imdecode(image_array, cv2.IMREAD_COLOR)
    if image_bgr is None:
        raise ValueError("Uploaded file is not a valid image.")
    return image_bgr


def inject_custom_css():
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700&display=swap');

        html, body, [class*="css"] {
            font-family: 'Plus Jakarta Sans', sans-serif;
        }

        .stApp {
            background: radial-gradient(circle at 50% 0%, #1a1d24 0%, #0D0F12 70%);
            color: #F8F9FA;
        }

        .main-title {
            font-size: 2.4rem;
            font-weight: 700;
            background: linear-gradient(135deg, #E2B066 0%, #F5D7A1 50%, #E85D75 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            margin-bottom: 0.2rem;
            text-align: center;
        }
        .sub-title {
            font-size: 1.0rem;
            color: #A0AAB8;
            text-align: center;
            margin-bottom: 1.8rem;
            font-weight: 400;
        }

        .glass-card {
            background: rgba(22, 25, 32, 0.85);
            backdrop-filter: blur(14px);
            -webkit-backdrop-filter: blur(14px);
            border: 1px solid rgba(226, 176, 102, 0.25);
            border-radius: 16px;
            padding: 22px;
            margin-bottom: 20px;
            box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.45);
        }

        .rank-badge {
            display: inline-block;
            background: linear-gradient(135deg, #E2B066, #C59348);
            color: #0D0F12;
            font-weight: 700;
            font-size: 0.85rem;
            padding: 4px 12px;
            border-radius: 20px;
            margin-bottom: 10px;
            text-transform: uppercase;
            letter-spacing: 0.5px;
        }

        .metric-container {
            background: rgba(26, 30, 40, 0.75);
            border: 1px solid rgba(255, 255, 255, 0.1);
            border-radius: 12px;
            padding: 14px;
            text-align: center;
        }
        .metric-val {
            font-size: 1.3rem;
            font-weight: 700;
            color: #E2B066;
        }
        .metric-lbl {
            font-size: 0.78rem;
            color: #A0AAB8;
            text-transform: uppercase;
            letter-spacing: 0.5px;
        }

        .swatch-box {
            width: 60px;
            height: 60px;
            border-radius: 12px;
            border: 2px solid rgba(255, 255, 255, 0.3);
            display: inline-block;
            box-shadow: 0 4px 12px rgba(0,0,0,0.6);
        }

        [data-testid="stSidebar"] {
            background-color: #14171E;
            border-right: 1px solid rgba(255, 255, 255, 0.08);
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    st.set_page_config(
        page_title="AI Foundation Shade Recommender",
        page_icon="💄",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_custom_css()

    st.markdown('<h1 class="main-title">✨ AI Foundation Shade Recommender</h1>', unsafe_allow_html=True)
    st.markdown(
        '<p class="sub-title">Color-Calibrated CIELAB Foundation Recommender with Virtual Try-On Simulator</p>',
        unsafe_allow_html=True,
    )

    catalog = get_shade_catalog()
    brands = get_available_brands(catalog)

    st.sidebar.markdown("### ⚙️ Analysis Controls")
    input_source = st.sidebar.radio("Select Input Source:", ["📸 Camera Capture", "📁 Upload Photo"])

    uploaded_file = None
    if input_source == "📁 Upload Photo":
        uploaded_file = st.sidebar.file_uploader(
            "Choose a clear facial photo (JPG, PNG)", type=["jpg", "jpeg", "png"]
        )
    else:
        camera_photo = st.sidebar.camera_input("Take a facial photo")
        if camera_photo is not None:
            uploaded_file = camera_photo

    selected_brand = st.sidebar.selectbox("Brand Filter:", brands, index=0)
    
    selected_product = "All Products"
    selected_undertone = "All Undertones"
    
    st.sidebar.markdown("---")
    st.sidebar.markdown("### 💡 AI Lighting Correction")
    use_color_constancy = st.sidebar.checkbox("✅ Auto-Fix Room Lighting", value=True)
    if use_color_constancy:
        st.sidebar.caption("✨ **How it works:** This AI mathematically estimates the color of your room's light bulb (e.g., yellow or blue tint) and removes it to find your true natural skin tone.")
    else:
        st.sidebar.caption("⚠️ **Warning:** Auto-Fix is off. Your room's lighting might change how your skin color looks to the AI.")
        
    lightness_adj = 0.0
    undertone_adj = 0.0

    st.sidebar.markdown("---")
    st.sidebar.markdown("### 👁️ Region Overlay Options")
    show_forehead = st.sidebar.checkbox("Forehead Zone (35%)", value=True)
    show_cheeks = st.sidebar.checkbox("Cheek Zones (30%)", value=True)
    show_jawline = st.sidebar.checkbox("Jawline Zone (35%)", value=True)

    active_regions = []
    if show_forehead:
        active_regions.append("forehead")
    if show_cheeks:
        active_regions.extend(["left_cheek", "right_cheek"])
    if show_jawline:
        active_regions.append("jawline")

    if uploaded_file is None:
        st.info("👈 Select an input source in the sidebar (Upload Photo or Take Camera Shot) to analyze your facial skin tone.")
        
        st.markdown(
            """
            <div class="glass-card">
                <h3>📊 Catalog Overview</h3>
                <p>The AI system evaluates against <b>777 authentic foundation product shades</b> across 5 global cosmetic lines:</p>
                <ul>
                    <li><b>MAC Cosmetics:</b> 185 shades</li>
                    <li><b>Estée Lauder:</b> 160 shades</li>
                    <li><b>L'Oréal:</b> 153 shades</li>
                    <li><b>FENTY BEAUTY by Rihanna:</b> 150 shades</li>
                    <li><b>Maybelline:</b> 129 shades</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    try:
        image_bgr = read_image_from_bytes(uploaded_file.read())
    except ValueError as exc:
        st.error(str(exc))
        return

    if is_blurry(image_bgr):
        st.warning("⚠️ The input image appears slightly blurry. For optimal shade accuracy, ensure sharp focus and good lighting.")

    brightness_status = check_brightness(image_bgr)
    if brightness_status == "dark":
        st.warning("⚠️ The input image appears too dark. For optimal shade accuracy, ensure you are in a well-lit room.")
    elif brightness_status == "overexposed":
        st.warning("⚠️ The input image appears overexposed (too bright). For optimal shade accuracy, avoid direct bright light or flash.")

    with st.spinner("Detecting facial landmarks and extracting skin tone coordinates..."):
        start_time = time.time()
        face_result = detect_face(image_bgr, max_faces=2)
        if face_result is None:
            st.error("❌ No face detected in the image. Please upload a clear, front-facing portrait photo.")
            return

        # Distance Check: Warn if the face is too far away (less than 15% of image width)
        xmin, ymin, xmax, ymax = face_result["bbox"]
        face_w = xmax - xmin
        orig_w = image_bgr.shape[1]
        
        if face_w < (orig_w * 0.15):
            st.warning("⚠️ The face appears too far away. For the most accurate skin tone analysis, please upload a closer portrait photo.")

        landmarks = extract_landmark_points(face_result["landmarks"], image_bgr.shape)
        is_multiple_faces = face_result["face_count"] > 1

        denoised_rgb, clean_bgr = preprocess_image(image_bgr, use_constancy=use_color_constancy)
        skin_masks = extract_skin_regions(denoised_rgb, landmarks)

        try:
            average_rgb, average_lab, region_stats = average_skin_color(
                denoised_rgb, skin_masks, lightness_offset=lightness_adj, undertone_offset=undertone_adj
            )
        except ValueError as err:
            st.error(str(err))
            return

        skin_description = describe_skin_tone(average_lab)
        ita_angle = calculate_ita(average_lab[0], average_lab[2])
        recommendations = recommend_shades(
            average_lab, catalog, top_n=3, selected_brand=selected_brand, selected_product=selected_product, selected_undertone=selected_undertone
        )
        elapsed_time = time.time() - start_time

    if is_multiple_faces:
        st.warning("ℹ️ Multiple faces detected. The primary face was selected automatically.")

    # Top Section: Skin Analytics
    st.markdown("### 🔬 Skin Tone Analytics & Physical Metrics")
    m1, m2, m3, m4, m5 = st.columns(5)
    with m1:
        st.markdown(
            f"""
            <div class="metric-container">
                <div class="metric-lbl">Skin Category</div>
                <div class="metric-val">{skin_description.split(' skin')[0]}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with m2:
        st.markdown(
            f"""
            <div class="metric-container">
                <div class="metric-lbl">ITA° Angle</div>
                <div class="metric-val">{ita_angle:.1f}°</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with m3:
        rgb_tuple = (int(average_rgb[0]), int(average_rgb[1]), int(average_rgb[2]))
        st.markdown(
            f"""
            <div class="metric-container">
                <div class="metric-lbl">Sampled RGB (True)</div>
                <div class="metric-val" style="font-size: 1.05rem;">{rgb_tuple}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with m4:
        st.markdown(
            f"""
            <div class="metric-container">
                <div class="metric-lbl">CIELAB (L*, a*, b*)</div>
                <div class="metric-val" style="font-size: 1.05rem;">({average_lab[0]:.1f}, {average_lab[1]:.1f}, {average_lab[2]:.1f})</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with m5:
        st.markdown(
            f"""
            <div class="metric-container">
                <div class="metric-lbl">Inference Time</div>
                <div class="metric-val">{elapsed_time:.3f}s</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<br>", unsafe_allow_html=True)

    # Middle Section: Image Visuals & Color Swatch Comparison
    col_img1, col_img2 = st.columns(2)
    with col_img1:
        st.subheader("📷 Original Image")
        st.image(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB), use_column_width=True)

    annotated = draw_region_overlay(image_bgr, skin_masks, show_regions=active_regions)
    with col_img2:
        st.subheader("🎯 Detected Skin Regions")
        st.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), use_column_width=True)

    st.markdown("---")

    # Recommendations Section
    st.markdown(f"### 💄 Top 3 Foundation Shade Recommendations ({selected_brand})")

    sampled_hex = f"#{int(average_rgb[0]):02x}{int(average_rgb[1]):02x}{int(average_rgb[2]):02x}"

    for rank, rec in enumerate(recommendations, start=1):
        confidence = calculate_confidence(rec["distance"])
        reasoning = generate_reason(average_lab, rec, skin_description)
        match_quality = describe_delta_e(rec["distance"])
        rec_title = rec["specific"] if rec["specific"] else rec["description"]
        rec_hex = rec["hex"]

        st.markdown(
            f"""
            <div class="glass-card">
                <span class="rank-badge">Rank #{rank} Match</span>
                <h3 style="margin-top: 0px; color: #F8F9FA;">{rec['brand']} — {rec['product']}</h3>
                <div style="display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 20px;">
                    <div>
                        <p style="font-size: 1.2rem; font-weight: 600; margin: 0;">Shade: {rec_title} ({rec['undertone']})</p>
                        <p style="color: #A0AAB8; margin: 4px 0 0 0;">Product Hex: <code>{rec_hex}</code> | Perceptual Distance (ΔE₀₀): <code>{rec['distance']:.2f}</code></p>
                    </div>
                    <div style="display: flex; align-items: center; gap: 16px;">
                        <div style="text-align: center;">
                            <div class="swatch-box" style="background-color: {sampled_hex};"></div>
                            <div style="font-size: 0.72rem; color: #A0AAB8; margin-top: 4px;">Sampled Skin</div>
                        </div>
                        <div style="font-size: 1.5rem; color: #E2B066; font-weight: 700;">➔</div>
                        <div style="text-align: center;">
                            <div class="swatch-box" style="background-color: {rec_hex};"></div>
                            <div style="font-size: 0.72rem; color: #A0AAB8; margin-top: 4px;">Product Shade</div>
                        </div>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.progress(int(confidence) / 100.0)
        st.write(f"**Confidence Rating:** `{confidence:.1f}%` ({match_quality})")

        with st.expander("📖 View Recommendation Rationale & Color Science"):
            st.markdown(reasoning)

        st.markdown("<br>", unsafe_allow_html=True)

    # Virtual Try-On Section
    st.markdown("---")
    st.markdown("### 💋 Interactive Virtual Foundation Try-On (Digital Swatch Test)")
    st.write("Apply any recommended foundation shade digitally onto your facial skin to preview coverage and blend accuracy in real-time.")

    c_ctrl1, c_ctrl2 = st.columns(2)

    with c_ctrl1:
        shade_options = {
            f"Rank #1: {recommendations[0]['brand']} - {recommendations[0]['specific'] or recommendations[0]['description']}": 0,
            f"Rank #2: {recommendations[1]['brand']} - {recommendations[1]['specific'] or recommendations[1]['description']}": 1,
            f"Rank #3: {recommendations[2]['brand']} - {recommendations[2]['specific'] or recommendations[2]['description']}": 2,
        }
        selected_shade_label = st.radio("Select Shade to Try On:", list(shade_options.keys()))
        selected_idx = shade_options[selected_shade_label]
        target_rec = recommendations[selected_idx]

    with c_ctrl2:
        coverage = st.slider("Foundation Coverage Intensity:", min_value=10, max_value=85, value=45, step=5, help="Adjust blend opacity (e.g. 25% Sheer, 45% Medium, 70% Full Coverage)")
        alpha_val = coverage / 100.0

    tryon_bgr = apply_virtual_foundation(image_bgr, skin_masks, target_rec["rgb"], coverage_alpha=alpha_val)

    st.markdown("<br>", unsafe_allow_html=True)
    c_try1, c_try2 = st.columns(2)
    
    with c_try1:
        st.subheader("Before (Original Skin)")
        st.image(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB), use_column_width=True)
        
    with c_try2:
        st.subheader(f"After (Virtual Try-On: {target_rec['brand']})")
        st.image(cv2.cvtColor(tryon_bgr, cv2.COLOR_BGR2RGB), use_column_width=True)

    # JSON Report Export
    st.markdown("---")
    report_data = {
        "skin_tone_description": skin_description,
        "ita_angle": ita_angle,
        "sampled_rgb": [int(average_rgb[0]), int(average_rgb[1]), int(average_rgb[2])],
        "sampled_cielab": [float(round(v, 2)) for v in average_lab],
        "top_recommendations": [
            {
                "rank": idx + 1,
                "brand": r["brand"],
                "product": r["product"],
                "shade": r["specific"] or r["description"],
                "hex": r["hex"],
                "undertone": r["undertone"],
                "ciede2000_distance": float(round(r["distance"], 3)),
                "confidence_percentage": float(round(calculate_confidence(r["distance"]), 1)),
                "match_quality": describe_delta_e(r["distance"]),
            }
            for idx, r in enumerate(recommendations)
        ],
    }
    json_str = json.dumps(report_data, indent=2)
    st.download_button(
        label="📥 Download JSON Analysis Report",
        data=json_str,
        file_name="foundation_shade_analysis.json",
        mime="application/json",
    )


if __name__ == "__main__":
    main()
