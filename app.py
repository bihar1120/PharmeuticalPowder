import streamlit as st
import cv2
import numpy as np
import os
from skimage.morphology import skeletonize
from scipy.ndimage import convolve
from PIL import Image

# Page Configuration
st.set_page_config(page_title="DeepPore Interpreter", layout="wide")

st.title("🔬 DeepPore: Advanced Pore Network Interpreter")
st.write("Bridging the gap between Pore Physics and Human Interpretation.")

# --- Functions (Same as your main.py) ---
def analyze_connectivity(skeleton):
    kernel = np.array([[1, 1, 1], [1, 10, 1], [1, 1, 1]])
    neighbor_count = convolve(skeleton.astype(int), kernel, mode='constant')
    return np.sum(neighbor_count >= 13)

# --- Sidebar for Upload ---
st.sidebar.header("Upload Section")
uploaded_files = st.sidebar.file_uploader("Choose Microstructure Images", type=['jpg', 'png', 'jpeg'], accept_multiple_files=True)

if uploaded_files:
    for uploaded_file in uploaded_files:
        # 1. Load and Display Image
        file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
        img = cv2.imdecode(file_bytes, cv2.IMREAD_GRAYSCALE)
        
        st.divider()
        col1, col2, col3 = st.columns([1, 1, 1.5])
        
        with col1:
            st.image(img, caption=f"Original: {uploaded_file.name}", use_container_width=True)
        
        # 2. Process Data
        pore_pixels = np.sum(img == 255)
        porosity = (pore_pixels / img.size) * 100
        
        binary_bool = (img == 255)
        skeleton = skeletonize(binary_bool)
        junction_count = analyze_connectivity(skeleton)
        
        with col2:
            # Display Skeleton in a nice color map
            st.image(skeleton.astype(np.uint8) * 255, caption="Pore Network Skeleton", use_container_width=True)
            
        with col3:
            st.subheader("Analysis Results")
            st.metric("Porosity", f"{porosity:.2f}%")
            st.metric("Network Junctions", junction_count)
            
            # NLP Interpretation
            if porosity > 20 and junction_count > 50:
                st.success("**Interpretation:** High Connectivity. Optimal for fluid transport.")
            elif porosity > 20:
                st.warning("**Interpretation:** High Porosity but low connectivity (Isolated Pores).")
            else:
                st.error("**Interpretation:** Low Flow Potential. Tight rock structure.")
                
else:
    st.info("👈 Please upload your sample images from the sidebar to begin analysis.")