
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="PlantCare AI",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# 2. CUSTOM DASHBOARD DESIGN
# ==========================================

st.markdown("""
<style>

.stApp {
    background-color: #101713;
    color: #e8f2eb;
}

[data-testid="stHeader"] {
    background: transparent;
}

.block-container {
    max-width: 1250px;
    padding-top: 2.5rem;
    padding-bottom: 3rem;
}

/* Sidebar */

[data-testid="stSidebar"] {
    background-color: #151f19;
    border-right: 1px solid #293b30;
}

[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 {
    color: #72e69a !important;
}

[data-testid="stSidebar"] p,
[data-testid="stSidebar"] span {
    color: #b7c9bc !important;
}

/* Main headings */

.stApp h1,
.stApp h2,
.stApp h3,
.stApp h4 {
    color: #e5f6e9;
}

/* Main paragraph text */

.stApp p,
.stApp label {
    color: #b7c9bc;
}

/* Dashboard cards */

[data-testid="stVerticalBlockBorderWrapper"] {
    background-color: #19251d;
    border: 1px solid #2b4232;
    border-radius: 14px;
    padding: 8px;
}

/* Metrics */

[data-testid="stMetric"] {
    background-color: #19251d;
    border: 1px solid #304936;
    border-radius: 12px;
    padding: 16px;
}

[data-testid="stMetricValue"] {
    color: #75e99a !important;
}

[data-testid="stMetricLabel"] {
    color: #b7c9bc !important;
}

/* Upload area */

[data-testid="stFileUploader"] {
    background-color: #19251d;
    border: 1px dashed #4b9160;
    border-radius: 14px;
    padding: 15px;
}

/* Buttons */

.stButton > button {
    background-color: #23834b;
    color: white !important;
    border: 1px solid #3ba967;
    border-radius: 9px;
    min-height: 45px;
    font-weight: 600;
}

.stButton > button:hover {
    background-color: #35a964;
    border-color: #66d98d;
}

/* Progress bars */

.stProgress > div > div > div {
    background-color: #42cf79;
}

/* Dividers */

hr {
    border-color: #2b3d30;
}

/* Footer */

.footer {
    text-align: center;
    color: #819589;
    font-size: 13px;
    padding: 20px;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# 3. LOAD TRAINED MODEL
# ==========================================

@st.cache_resource
def load_model():
    return tf.keras.models.load_model("ft2_model.keras")


model = load_model()


# ==========================================
# 4. LOAD DISEASE CLASS NAMES
# ==========================================

with open("class_names.txt", "r") as file:
    class_names = [
        line.strip() for line in file
    ]


# ==========================================
# 5. IMAGE PROCESSING
# ==========================================

def process_image(uploaded_file):

    image = Image.open(
        uploaded_file
    ).convert("RGB")

    resized_image = image.resize((224, 224))

    image_array = np.array(resized_image)

    image_array = np.expand_dims(
        image_array,
        axis=0
    )

    return image, image_array


# ==========================================
# 6. DISEASE PREDICTION
# ==========================================

def predict_disease(image_array):

    predictions = model.predict(
        image_array,
        verbose=0
    )[0]

    top_indices = predictions.argsort()[-3:][::-1]

    results = []

    for index in top_indices:

        results.append({
            "name": class_names[index],
            "confidence": float(predictions[index])
        })

    return results


# ==========================================
# 7. FORMAT DISEASE NAME
# ==========================================

def format_name(name):

    return (
        name.replace("___", " - ")
        .replace("_", " ")
    )


# ==========================================
# 8. SIDEBAR
# ==========================================

with st.sidebar:

    st.markdown("# 🌿 PlantCare AI")

    st.caption("INTELLIGENT PLANT HEALTH PLATFORM")

    st.divider()

    st.markdown("### NAVIGATION")

    st.markdown("🏠  Dashboard")

    st.markdown("🔬  Disease Detection")

    st.markdown("🧠  Model Information")

    st.divider()

    st.markdown("### MODEL STATUS")

    st.success("AI Model Loaded")

    st.write("**Architecture:** MobileNetV2")

    st.write("**Input Size:** 224 × 224")

    st.write("**Validation Accuracy:** 95%")

    st.divider()

    st.markdown("### TECHNOLOGIES")

    st.write("Python")

    st.write("TensorFlow")

    st.write("MobileNetV2")

    st.write("Streamlit")

    st.divider()

    st.markdown("### PROJECT CREDIT")

    st.caption("Adapted from the original repository:")

    st.markdown(
        "[Kaizen0AI / plant-disease-detector]"
        "(https://github.com/Kaizen0AI/plant-disease-detector)"
    )

    st.caption("Academic CGIP Project")


# ==========================================
# 9. DASHBOARD HEADER
# ==========================================

st.caption("PLANT HEALTH INTELLIGENCE / DASHBOARD")

st.title("🌿 PlantCare AI")

st.write(
    "Smart Plant Disease Detection for a Healthier Tomorrow"
)

st.divider()


# ==========================================
# 10. OVERVIEW CARDS
# ==========================================

st.markdown("### Platform Overview")

col1, col2, col3 = st.columns(3)

with col1:

    with st.container(border=True):

        st.markdown("#### 🧠 AI ENGINE")

        st.markdown("**MobileNetV2**")

        st.caption("Deep learning classification model")

with col2:

    with st.container(border=True):

        st.markdown("#### 🎯 MODEL ACCURACY")

        st.markdown("**95%**")

        st.caption("Reported validation accuracy")

with col3:

    with st.container(border=True):

        st.markdown("#### ⚡ ANALYSIS")

        st.markdown("**Real-time**")

        st.caption("Image-based prediction")


st.divider()


# ==========================================
# 11. DISEASE DETECTION SECTION
# ==========================================

st.markdown("### 🔬 Plant Disease Detection")

st.write(
    "Upload a plant leaf image and let the AI model "
    "analyse its visual characteristics."
)

uploaded_file = st.file_uploader(
    "Upload plant leaf image",
    type=["jpg", "jpeg", "png"]
)


# ==========================================
# 12. IMAGE PREVIEW AND PREDICTION
# ==========================================

if uploaded_file is not None:

    image, image_array = process_image(
        uploaded_file
    )

    left, right = st.columns(
        [1, 1],
        gap="large"
    )

    with left:

        st.markdown("#### Uploaded Image")

        st.image(
            image,
            use_container_width=True
        )

        st.caption(
            f"Filename: {uploaded_file.name}"
        )

    with right:

        st.markdown("#### Analysis Workspace")

        with st.container(border=True):

            st.markdown("### Image Ready")

            st.write(
                "Your image has been uploaded successfully."
            )

            st.write(
                "Start the AI analysis to view the "
                "predicted disease classifications."
            )

            analyse = st.button(
                "🔬 Analyse Plant Health",
                use_container_width=True
            )


    # ======================================
    # 13. DISPLAY PREDICTION RESULTS
    # ======================================

    if analyse:

        with st.spinner(
            "AI engine is analysing the leaf image..."
        ):

            results = predict_disease(image_array)

        best = results[0]

        disease = best["name"]

        confidence = best["confidence"]

        st.divider()

        st.markdown("### 📊 Prediction Results")

        result1, result2 = st.columns(2)

        with result1:

            st.markdown("#### Detected Classification")

            st.success(format_name(disease))

        with result2:

            st.metric(
                "Prediction Confidence",
                f"{confidence:.2%}"
            )

        st.progress(
            min(max(confidence, 0.0), 1.0),
            text="Top prediction confidence"
        )

        st.markdown("#### Top 3 Predictions")

        for number, result in enumerate(
            results,
            start=1
        ):

            with st.container(border=True):

                st.markdown(
                    f"**{number}. {format_name(result['name'])}**"
                )

                st.progress(
                    min(
                        max(result["confidence"], 0.0),
                        1.0
                    ),
                    text=f"{result['confidence']:.2%}"
                )

        st.info(
            "These are AI-generated classifications, "
            "not confirmed agricultural diagnoses. "
            "Verify the results before selecting a treatment."
        )


# ==========================================
# 14. EMPTY DASHBOARD STATE
# ==========================================

else:

    st.info(
        "Upload a leaf image to start your plant health analysis."
    )

    st.markdown("### How PlantCare AI Works")

    step1, step2, step3 = st.columns(3)

    with step1:

        with st.container(border=True):

            st.markdown("### 01")

            st.markdown("**UPLOAD IMAGE**")

            st.caption(
                "Select a clear photograph of a plant leaf."
            )

    with step2:

        with st.container(border=True):

            st.markdown("### 02")

            st.markdown("**AI ANALYSIS**")

            st.caption(
                "MobileNetV2 analyses the uploaded image."
            )

    with step3:

        with st.container(border=True):

            st.markdown("### 03")

            st.markdown("**VIEW RESULTS**")

            st.caption(
                "Review the top three predicted classes."
            )


# ==========================================
# 15. FOOTER
# ==========================================

st.divider()

st.markdown("""
<div class="footer">
    <h3>🌿 PlantCare AI</h3>
    Smart Plant Disease Detection for a Healthier Tomorrow
    <br><br>
    Academic CGIP Project
    <br>
    Powered by Deep Learning and Computer Vision
    <br><br>
    Adapted from the original Kaizen0AI project.
</div>
""", unsafe_allow_html=True)
