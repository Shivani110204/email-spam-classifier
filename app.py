import streamlit as st
import pandas as pd
import tempfile
import os
import time
from src.pipeline.prediction_pipeline import PredictionPipeline

# ---------------------------------------------------
# PAGE CONFIGURATION
# ---------------------------------------------------

st.set_page_config(
    page_title="AI-Based Spam Detection System",
    page_icon="🛡️",
    layout="centered"
)

# ---------------------------------------------------
# CUSTOM CSS
# ---------------------------------------------------

st.markdown("""
<style>
.main {
    padding-top: 1rem;
}

.stButton > button {
    border-radius: 10px;
    height: 3em;
    font-weight: bold;
}

.result-box {
    padding: 1rem;
    border-radius: 10px;
    margin-top: 1rem;
}
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------
# SIDEBAR
# ---------------------------------------------------

with st.sidebar:
    st.title("📌 Project Info")
    st.markdown("---")

    st.write("### AI Spam Detection")
    st.write(
        """
        This project analyzes email content using:
        - NLP Techniques
        - TF-IDF Vectorization
        - Machine Learning Models
        """
    )

    st.markdown("---")

    st.write("### Developed By")
    st.write("Shivani Jindal")

    st.markdown("---")

    st.info("Supports both single email and MBOX file analysis.")

# ---------------------------------------------------
# LOAD PIPELINE
# ---------------------------------------------------

@st.cache_resource
def get_pipeline():
    return PredictionPipeline(load_models=True)

try:
    pipeline = get_pipeline()
except Exception as e:
    st.error(f"Error loading models: {str(e)}")
    st.stop()

# ---------------------------------------------------
# MAIN HEADER
# ---------------------------------------------------

st.title("🛡️ AI-Based Spam Detection System")

st.markdown(
    """
Analyze and classify email content using Natural Language Processing (NLP),
TF-IDF vectorization, and Machine Learning algorithms.
"""
)

st.markdown("---")

# ---------------------------------------------------
# TABS
# ---------------------------------------------------

tab1, tab2 = st.tabs(["📨 Single Email Analysis", "📂 Batch MBOX Processing"])

# ---------------------------------------------------
# SINGLE EMAIL TAB
# ---------------------------------------------------

with tab1:

    st.header("Analyze a Single Email")

    email_text = st.text_area(
        "Paste the email content below:",
        height=220,
        placeholder="Example: Congratulations! You have won a free reward..."
    )

    if st.button("Analyze Email", type="primary"):

        if email_text.strip():

            with st.spinner("Running spam analysis..."):

                try:
                    result = pipeline.predict_single_email(email_text)

                    prediction = result['prediction']
                    confidence = result.get('confidence', 0)

                    st.markdown("---")

                    if prediction == "Spam":
                        st.error("🚨 Result: This email is classified as SPAM")
                    else:
                        st.success("✅ Result: This email is classified as HAM (Safe Email)")

                    if confidence:
                        st.info(f"Prediction Confidence: {confidence:.1f}%")

                except Exception as e:
                    st.error(f"Error analyzing email: {str(e)}")

        else:
            st.warning("Please paste email content before analysis.")

# ---------------------------------------------------
# MBOX TAB
# ---------------------------------------------------

with tab2:

    st.header("Batch Email Processing")

    st.write(
        "Upload an MBOX file to classify multiple emails automatically."
    )

    uploaded_file = st.file_uploader(
        "Upload MBOX/TXT File",
        type=['mbox', 'txt']
    )

    if uploaded_file is not None:

        st.success(f"Uploaded File: {uploaded_file.name}")

        if st.button("Start Batch Analysis"):

            with st.spinner("Processing emails... Please wait."):

                try:

                    # Save uploaded file temporarily
                    with tempfile.NamedTemporaryFile(delete=False, suffix='.mbox') as tmp_file:
                        tmp_file.write(uploaded_file.getvalue())
                        tmp_path = tmp_file.name

                    try:

                        # Predict emails
                        df = pipeline.predict_mbox_file(tmp_path)

                        # Metrics
                        spam_count = len(df[df['Prediction'] == 'Spam'])
                        ham_count = len(df[df['Prediction'] == 'Ham'])

                        st.markdown("---")
                        st.subheader("Analysis Summary")

                        col1, col2, col3 = st.columns(3)

                        col1.metric("Total Emails", len(df))
                        col2.metric("Spam Emails", spam_count)
                        col3.metric("Safe Emails", ham_count)

                        st.markdown("---")

                        st.subheader("Preview Results")

                        st.dataframe(
                            df[['Time', 'Subject', 'Prediction']].head(10),
                            use_container_width=True
                        )

                        # Download CSV
                        csv = df.to_csv(index=False).encode('utf-8')

                        st.download_button(
                            label="⬇ Download Full CSV Report",
                            data=csv,
                            file_name=f"email_predictions_{int(time.time())}.csv",
                            mime="text/csv",
                        )

                    finally:

                        # Delete temp file
                        if os.path.exists(tmp_path):
                            try:
                                os.unlink(tmp_path)
                            except:
                                pass

                except Exception as e:
                    st.error(f"Error processing file: {str(e)}")