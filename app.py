
import streamlit as st
import cv2
import tempfile
import os
import json
import pandas as pd
from PIL import Image

from main import detect_objects, COCO_CLASSES


# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Smart Vision | AI Analytics",
    page_icon="👁️",
    layout="wide",
    initial_sidebar_state="expanded"
)
st.markdown("""
<style>
.hero {
    background: linear-gradient(120deg, #101c35, #123b55);
    padding: 30px;
    border-radius: 18px;
    border: 1px solid #164e63;
    margin-bottom: 25px;
}

.hero-tag {
    color: #22d3ee;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 3px;
}

.hero-title {
    color: white;
    font-size: 38px;
    font-weight: 800;
    margin-top: 12px;
}

.hero-subtitle {
    color: #b8c7d9;
    font-size: 15px;
    margin-top: 8px;
}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero">
    <div class="hero-tag">AI COMPUTER VISION PLATFORM</div>
    <div class="hero-title">👁️ Smart Vision Analytics</div>
    <div class="hero-subtitle">
        Intelligent Object Detection & Scene Understanding
    </div>
</div>
""", unsafe_allow_html=True)


# ============================================================
# 2. CUSTOM CSS THEME
# ============================================================

st.markdown("""
<style>

/* ---------- GLOBAL THEME ---------- */

.stApp {
    background-color: #080e1b;
    color: #e5edf7;
}

.block-container {
    max-width: 1500px;
    padding: 2rem 3rem 3rem;
}

[data-testid="stHeader"] {
    background: transparent;
}

html, body, [class*="css"] {
    font-family: Arial, sans-serif;
}

/* ---------- SIDEBAR ---------- */

[data-testid="stSidebar"] {
    background-color: #101a2b;
    border-right: 1px solid #25364e;
}

[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 {
    color: #f1f5f9;
}

[data-testid="stSidebar"] p {
    color: #9aafc7;
}

/* ---------- HERO HEADER ---------- */

.hero {
    background: linear-gradient(
        120deg,
        #142c49 0%,
        #123c50 55%,
        #10253f 100%
    );
    border: 1px solid #276078;
    border-radius: 20px;
    padding: 38px 40px;
    margin: 10px 0 30px;
    box-shadow: 0 12px 35px rgba(0,0,0,0.22);
}

.hero-tag {
    display: inline-block;
    color: #67e8f9;
    background: rgba(34,211,238,0.12);
    border: 1px solid rgba(103,232,249,0.3);
    border-radius: 30px;
    padding: 7px 13px;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 1.5px;
}

.hero-title {
    color: #ffffff;
    font-size: 38px;
    font-weight: 800;
    margin-top: 18px;
    letter-spacing: -1px;
}

.hero-subtitle {
    color: #bfd2e4;
    font-size: 15px;
    line-height: 1.8;
    margin-top: 10px;
}

/* ---------- SECTION HEADINGS ---------- */

.section-heading {
    color: #f1f5f9;
    font-size: 21px;
    font-weight: 700;
    margin: 28px 0 16px;
}

/* ---------- METRIC CARDS ---------- */

.metric-card {
    background: linear-gradient(
        145deg,
        #17253a,
        #111c2d
    );
    border: 1px solid #2b405a;
    border-radius: 16px;
    padding: 22px;
    min-height: 125px;
    box-shadow: 0 6px 20px rgba(0,0,0,0.12);
}

.metric-label {
    color: #9aafc7;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 1px;
}

.metric-value {
    color: #67e8f9;
    font-size: 29px;
    font-weight: 800;
    margin-top: 12px;
}

.metric-caption {
    color: #71869e;
    font-size: 11px;
    margin-top: 5px;
}

/* ---------- BUTTONS ---------- */

.stButton > button {
    background: linear-gradient(
        100deg,
        #0891b2,
        #2563eb
    );
    color: white;
    border: none;
    border-radius: 10px;
    font-weight: 700;
    min-height: 45px;
    transition: 0.2s ease;
}

.stButton > button:hover {
    background: linear-gradient(
        100deg,
        #0e7490,
        #1d4ed8
    );
    color: white;
    border: none;
}

/* ---------- DOWNLOAD BUTTONS ---------- */

.stDownloadButton > button {
    background: #162b40;
    color: #67e8f9;
    border: 1px solid #28627b;
    border-radius: 10px;
    min-height: 45px;
    font-weight: 600;
}

.stDownloadButton > button:hover {
    background: #20435c;
    color: white;
    border-color: #67e8f9;
}

/* ---------- UPLOADER ---------- */

[data-testid="stFileUploader"] {
    background: #111e30;
    border: 1px dashed #3d6684;
    border-radius: 14px;
    padding: 16px;
}

/* ---------- IMAGES ---------- */

[data-testid="stImage"] img {
    border-radius: 12px;
}

/* ---------- TABLES ---------- */

[data-testid="stDataFrame"] {
    border: 1px solid #2b405a;
    border-radius: 12px;
}

/* ---------- TABS ---------- */

.stTabs [data-baseweb="tab"] {
    color: #a9bdd1;
    font-weight: 600;
}

.stTabs [aria-selected="true"] {
    color: #67e8f9 !important;
}

/* ---------- DIVIDERS ---------- */

hr {
    border-color: #29394e;
}

/* ---------- FOOTER ---------- */

.footer {
    text-align: center;
    color: #71869e;
    font-size: 12px;
    padding: 35px 0 10px;
}

</style>
""", unsafe_allow_html=True)


# ============================================================
# 3. REUSABLE FUNCTIONS
# ============================================================

def metric_card(label, value, caption=""):
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
            <div class="metric-caption">{caption}</div>
        </div>
        """,
        unsafe_allow_html=True
    )


def section_heading(title):
    st.markdown(
        f'<div class="section-heading">{title}</div>',
        unsafe_allow_html=True
    )


# ============================================================
# 4. SIDEBAR SETTINGS
# ============================================================

with st.sidebar:

    st.markdown("## 👁️ Smart Vision")

    st.caption("AI-Powered Vision Analytics")

    st.divider()

    st.markdown("### ⚙️ Detection Settings")

    model_name = st.selectbox(
    "YOLO Model",
    ["yolo26s.pt", "yolo26m.pt"],
    index=0,
    help="Choose the YOLO26 model for detection."
)

    confidence = st.slider(
        "Confidence Threshold",
        min_value=0.10,
        max_value=0.90,
        value=0.25,
        step=0.05,
        help="Minimum confidence required for a detection."
    )

    st.caption(
        f"Current confidence threshold: {confidence:.2f}"
    )

    st.divider()

    st.markdown("### 🎯 Object Classes")

    all_classes = list(COCO_CLASSES.values())

    selected_classes = st.multiselect(
        "Select classes to detect",
        options=all_classes,
        default=all_classes
    )

    st.caption(
        f"{len(selected_classes)} of {len(all_classes)} classes selected"
    )

    st.divider()

    with st.expander("About Smart Vision"):

        st.write(
            "Smart Vision uses YOLO object detection "
            "and OpenCV to identify objects, analyse "
            "scenes and generate detection reports."
        )

        st.caption(
            "YOLOv26 | OpenCV | Python | Streamlit"
        )


# ============================================================
# HERO HEADER - NATIVE STREAMLIT VERSION
# ============================================================

st.markdown(
    """
    <style>
    .hero-box {
        background: linear-gradient(120deg, #142c49, #123c50);
        border: 1px solid #276078;
        border-radius: 20px;
        padding: 35px;
        margin: 10px 0 25px;
    }
    </style>
    """,
    unsafe_allow_html=True
)

st.markdown(
    """
    <div class="hero-box">
        <h1 style="color:white; font-size:36px;">
            👁️ Smart Vision Analytics
        </h1>
        <p style="color:#67e8f9; font-weight:bold;">
            AI COMPUTER VISION PLATFORM
        </p>
        <p style="color:#bfd2e4;">
            Intelligent Object Detection &amp; Scene Understanding
        </p>
        <p style="color:#bfd2e4;">
            Upload an image, detect objects and explore visual analytics.
        </p>
    </div>
    """,
    unsafe_allow_html=True
)


# ============================================================
# 6. IMAGE UPLOAD WORKSPACE
# ============================================================

section_heading("📤 Upload Image")

uploaded_file = st.file_uploader(
    "Choose an image to analyse",
    type=["jpg", "jpeg", "png"],
    help="Upload a JPG, JPEG or PNG image."
)


# ============================================================
# 7. EMPTY STATE
# ============================================================

if uploaded_file is None:
 st.html("""
<div style="text-align:center; padding:30px 10px;">

    <div style="font-size:55px;">🔍</div>

    <div style="font-size:24px; color:#f1f5f9;
                font-weight:700; margin:15px 0;">
        Ready to Analyse
    </div>

    <div style="color:#94a3b8; font-size:14px; line-height:1.8;">
        Upload an image to start object detection
        <br>
        and explore intelligent scene analytics.
    </div>

</div>
""")
# ============================================================
# 8. IMAGE PROCESSING
# ============================================================

else:

    image = Image.open(uploaded_file).convert("RGB")

    st.success(
        f"Image uploaded successfully: {uploaded_file.name}"
    )

    with st.expander("Preview Uploaded Image", expanded=True):

        st.image(
            image,
            caption="Input Image",
            use_container_width=True
        )

    st.markdown("")

    if st.button(
        "🚀 Run Object Detection",
        type="primary",
        use_container_width=True
    ):

        if not selected_classes:

            st.warning(
                "Please select at least one object class."
            )

        else:

            image_path = None

            try:

                # Save uploaded image temporarily
                with tempfile.NamedTemporaryFile(
                    delete=False,
                    suffix=".jpg"
                ) as temp_file:

                    image.save(temp_file.name)
                    image_path = temp_file.name

                # Run detection
                with st.spinner(
                    "🔍 Analysing image with YOLO..."
                ):

                    (
                        result_image,
                        analytics,
                        performance,
                        detections
                    ) = detect_objects(
                        image_path,
                        confidence=confidence,
                        selected_classes=selected_classes,
                        model_name=model_name
                    )

                # Convert BGR to RGB
                result_image = cv2.cvtColor(
                    result_image,
                    cv2.COLOR_BGR2RGB
                )

                st.success(
                    "Detection completed successfully!"
                )

                # ====================================================
                # 9. DETECTION OVERVIEW
                # ====================================================

                section_heading("📊 Detection Overview")

                m1, m2, m3, m4 = st.columns(4)

                with m1:
                    metric_card(
                        "TOTAL OBJECTS",
                        analytics["total_objects"],
                        "Objects detected"
                    )

                with m2:
                    metric_card(
                        "UNIQUE CLASSES",
                        analytics["unique_classes"],
                        "Different categories"
                    )

                with m3:
                    metric_card(
                        "AVG. CONFIDENCE",
                        f'{analytics["average_confidence"] * 100:.2f}%',
                        "Detection confidence"
                    )

                with m4:
                    metric_card(
                        "INFERENCE TIME",
                        f'{performance["inference_time_ms"]:.2f} ms',
                        "Model prediction time"
                    )

                # ====================================================
                # 10. IMAGE COMPARISON
                # ====================================================

                section_heading("🖼️ Visual Inspection")

                col1, col2 = st.columns(2, gap="large")

                with col1:

                    st.markdown("**01 / Original Image**")

                    st.image(
                        image,
                        use_container_width=True
                    )

                with col2:

                    st.markdown("**02 / Detection Output**")

                    st.image(
                        result_image,
                        use_container_width=True
                    )

                # ====================================================
                # 11. ANALYTICS TABS
                # ====================================================

                st.divider()

                tab1, tab2, tab3 = st.tabs([
                    "📈 Scene Analytics",
                    "🔎 Detection Details",
                    "⚡ Performance"
                ])

                # ----------------------------------------------------
                # TAB 1: SCENE ANALYTICS
                # ----------------------------------------------------

                with tab1:

                    st.markdown("### Class-wise Object Distribution")

                    class_counts = analytics["class_counts"]

                    if class_counts:

                        chart_data = pd.DataFrame(
                            list(class_counts.items()),
                            columns=["Object Class", "Count"]
                        ).set_index("Object Class")

                        st.bar_chart(
                            chart_data,
                            horizontal=True,
                            height=400
                        )

                        st.markdown("### Class Summary")

                        st.dataframe(
                            chart_data,
                            use_container_width=True
                        )

                    else:

                        st.info(
                            "No objects were detected in this image."
                        )

                # ----------------------------------------------------
                # TAB 2: DETECTION DETAILS
                # ----------------------------------------------------

                with tab2:

                    st.markdown("### Individual Detection Records")

                    if detections:

                        detection_df = pd.DataFrame([
                            {
                                "Object Class": d["class_name"],
                                "Confidence": round(
                                    d["confidence"], 4
                                ),
                                "Bounding Box": str(
                                    d["bounding_box"]
                                )
                            }
                            for d in detections
                        ])

                        st.dataframe(
                            detection_df,
                            use_container_width=True,
                            hide_index=True
                        )

                        st.caption(
                            f"Total detection records: {len(detections)}"
                        )

                    else:

                        st.info(
                            "No detection records available."
                        )

                # ----------------------------------------------------
                # TAB 3: PERFORMANCE
                # ----------------------------------------------------

                with tab3:

                    st.markdown("### Processing Performance")

                    p1, p2, p3 = st.columns(3)

                    with p1:

                        metric_card(
                            "MODEL LOADING",
                            f'{performance["model_load_time_ms"]:.2f} ms'
                        )

                    with p2:

                        metric_card(
                            "INFERENCE TIME",
                            f'{performance["inference_time_ms"]:.2f} ms'
                        )

                    with p3:

                        metric_card(
                            "TOTAL PROCESSING",
                            f'{performance["total_processing_time_ms"]:.2f} ms'
                        )

                    st.caption(
                        "Performance values are provided by "
                        "the detection pipeline."
                    )

                # ====================================================
                # 12. DOWNLOAD SECTION
                # ====================================================

                st.divider()

                section_heading("📥 Export Analysis")

                d1, d2 = st.columns(2)

                # Encode annotated image
                result_bgr = cv2.cvtColor(
                    result_image,
                    cv2.COLOR_RGB2BGR
                )

                success, image_buffer = cv2.imencode(
                    ".jpg",
                    result_bgr
                )

                if success:

                    with d1:

                        st.download_button(
                            "⬇️ Download Annotated Image",
                            data=image_buffer.tobytes(),
                            file_name="smart_vision_result.jpg",
                            mime="image/jpeg",
                            use_container_width=True
                        )

                # Generate JSON report
                report = {
                    "model": model_name,
                    "confidence_threshold": confidence,
                    "analytics": analytics,
                    "performance": performance,
                    "detections": detections
                }

                with d2:

                    st.download_button(
                        "⬇️ Download JSON Report",
                        data=json.dumps(
                            report,
                            indent=4,
                            default=str
                        ),
                        file_name="smart_vision_report.json",
                        mime="application/json",
                        use_container_width=True
                    )

            except Exception as e:

                st.error(
                    f"An error occurred during detection: {str(e)}"
                )

            finally:

                if image_path and os.path.exists(image_path):
                    os.remove(image_path)


# ============================================================
# 13. FOOTER
# ============================================================
st.html("""
<div style="text-align:center; padding:25px 10px;
            color:#94a3b8; font-size:13px; line-height:1.8;">

    <b style="color:#f1f5f9; font-size:17px;">
        SMART VISION ANALYTICS
    </b>
    <br><br>
    YOLOv8 · OpenCV · Python · Streamlit
    <br>
    Intelligent Vision. Meaningful Insights.

</div>
""")