import streamlit as st
import cv2
import numpy as np
import pandas as pd
import sys
import os
from PIL import Image
import tempfile

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.main import process_datasheet

# Page config
st.set_page_config(
    page_title="Soil Datasheet Transcriber",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Custom CSS for mobile-friendly design
st.markdown("""
<style>
    .main {
        padding: 1rem;
    }
    .stButton button {
        width: 100%;
        background-color: #4CAF50;
        color: white;
        padding: 0.75rem;
        font-size: 1.1rem;
        border-radius: 8px;
    }
    h1 {
        color: #2E7D32;
        text-align: center;
    }
    .upload-section {
        background-color: #f5f5f5;
        padding: 1.5rem;
        border-radius: 10px;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

# Title
st.title("🌱 Soil Datasheet Transcriber")
st.markdown("### Automated transcription of handwritten field datasheets")

# Instructions
with st.expander("📋 How to use", expanded=False):
    st.markdown("""
    1. Take a photo of your filled datasheet
    2. Upload the image below
    3. Click "Process Datasheet"
    4. Download the results as CSV
    
    **Tips:**
    - Ensure good lighting
    - Capture the entire sheet
    - Avoid shadows and reflections
    """)

# File upload
st.markdown('<div class="upload-section">', unsafe_allow_html=True)
uploaded_file = st.file_uploader(
    "Upload Datasheet Image",
    type=["jpg", "jpeg", "png"],
    help="Take a photo of your datasheet or upload an existing image"
)
st.markdown('</div>', unsafe_allow_html=True)

if uploaded_file is not None:
    # Display the uploaded image
    image = Image.open(uploaded_file)
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.subheader("📷 Uploaded Image")
        st.image(image, use_column_width=True)
    
    # Process button
    if st.button("🚀 Process Datasheet"):
        with st.spinner("Processing... This may take a few moments."):
            try:
                # Save uploaded file temporarily
                with tempfile.NamedTemporaryFile(delete=False, suffix='.jpg') as tmp_file:
                    tmp_file.write(uploaded_file.getvalue())
                    tmp_path = tmp_file.name
                
                # Create output path
                output_path = tempfile.mktemp(suffix='.csv')
                
                # Process the datasheet
                df = process_datasheet(tmp_path, output_path, model=None)
                
                # Display results
                with col2:
                    st.subheader("📊 Results")
                    st.success(f"✅ Found {len(df)} cells")
                    
                    # Show preview
                    st.dataframe(df.head(10), use_container_width=True)
                    
                    if len(df) > 10:
                        st.info(f"Showing first 10 of {len(df)} cells")
                
                # Download button
                st.download_button(
                    label="📥 Download Full Results (CSV)",
                    data=df.to_csv(index=False),
                    file_name="datasheet_results.csv",
                    mime="text/csv",
                    use_container_width=True
                )
                
                # Cleanup
                os.unlink(tmp_path)
                if os.path.exists(output_path):
                    os.unlink(output_path)
                
            except Exception as e:
                st.error(f"❌ Error processing image: {str(e)}")
                st.exception(e)

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #666;'>
    <small>
    🔬 Built for agroecology research | 
    Powered by OpenCV & TensorFlow
    </small>
</div>
""", unsafe_allow_html=True)

# Info sidebar (collapsed by default on mobile)
with st.sidebar:
    st.header("ℹ️ About")
    st.markdown("""
    This tool uses computer vision and deep learning to:
    1. Detect and align the datasheet
    2. Extract individual table cells
    3. Recognize handwritten values
    4. Export to structured CSV
    
    **Note:** OCR model is currently in development. 
    The current version extracts cell locations.
    """)
    
    st.header("⚙️ Settings")
    st.checkbox("Debug mode", value=False, help="Show additional debug information")
