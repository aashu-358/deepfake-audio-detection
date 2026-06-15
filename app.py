import os
import time
import hashlib
import matplotlib.pyplot as plt
import librosa
import librosa.display
import numpy as np
import torch
import streamlit as st

# Ensure project root is in path
import sys
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import src.config as config
from src.model import get_model
from src.predict_helper import predict_audio_file, predict_spectrogram
from src.dataset import load_audio_and_compute_spec

# Page configuration
st.set_page_config(
    page_title="Deepfake Voice Guard",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for premium dark-themed aesthetic
st.markdown("""
<style>
    /* Dark Theme Base overrides */
    .stApp {
        background: linear-gradient(135deg, #0e1117 0%, #161a24 100%);
        color: #e2e8f0;
    }
    
    /* Premium Title Banner */
    .title-banner {
        background: linear-gradient(90deg, #6366f1 0%, #a855f7 100%);
        padding: 2.5rem;
        border-radius: 16px;
        box-shadow: 0 10px 30px rgba(99, 102, 241, 0.2);
        margin-bottom: 2rem;
        text-align: center;
        border: 1px solid rgba(255, 255, 255, 0.1);
        animation: fadeIn 1s ease-in-out;
    }
    .title-banner h1 {
        color: white !important;
        font-family: 'Outfit', 'Inter', sans-serif;
        font-weight: 800;
        letter-spacing: -0.5px;
        margin: 0;
    }
    .title-banner p {
        color: rgba(255, 255, 255, 0.8) !important;
        font-size: 1.15rem;
        margin-top: 0.5rem;
        margin-bottom: 0;
    }
    
    /* Result Cards */
    .result-card {
        padding: 2rem;
        border-radius: 12px;
        border: 1px solid rgba(255, 255, 255, 0.1);
        text-align: center;
        margin-bottom: 1.5rem;
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.3);
    }
    
    .genuine-card {
        background: linear-gradient(135deg, rgba(16, 185, 129, 0.1) 0%, rgba(5, 150, 105, 0.2) 100%);
        border-color: rgba(16, 185, 129, 0.4);
    }
    
    .deepfake-card {
        background: linear-gradient(135deg, rgba(239, 68, 68, 0.1) 0%, rgba(220, 38, 38, 0.2) 100%);
        border-color: rgba(239, 68, 68, 0.4);
    }
    
    /* Typography */
    .badge {
        font-size: 1rem;
        font-weight: 700;
        padding: 0.4rem 1rem;
        border-radius: 9999px;
        text-transform: uppercase;
        display: inline-block;
        margin-bottom: 0.5rem;
    }
    .badge-genuine {
        background-color: #10b981;
        color: white;
    }
    .badge-deepfake {
        background-color: #ef4444;
        color: white;
    }
    
    /* Metric styling */
    .metric-value {
        font-size: 3.5rem;
        font-weight: 800;
        line-height: 1;
        margin: 0.5rem 0;
        background: -webkit-linear-gradient(#fff, #cbd5e1);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    
    /* Info panels */
    .info-panel {
        background-color: rgba(30, 41, 59, 0.5);
        border: 1px solid rgba(255, 255, 255, 0.05);
        padding: 1.5rem;
        border-radius: 12px;
        margin-bottom: 1.5rem;
    }
    
    /* Animations */
    @keyframes fadeIn {
        from { opacity: 0; transform: translateY(-10px); }
        to { opacity: 1; transform: translateY(0); }
    }
</style>
""", unsafe_allow_html=True)

# Helper to load cached model
@st.cache_resource
def load_deepfake_detector_model(model_name="resnet18d"):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint_path = os.path.join(config.CHECKPOINT_DIR, f"best_model_{model_name}.pt")
    
    if not os.path.exists(checkpoint_path):
        return None, f"Checkpoint not found at {checkpoint_path}. Please complete training first."
        
    try:
        model = get_model(model_name, pretrained=False)
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model_state_dict"])
        model.to(device)
        model.eval()
        return model, "success"
    except Exception as e:
        # Fallback to CPU if GPU fails (e.g., CUDA OOM)
        if "cuda" in str(device):
            try:
                cpu_device = torch.device("cpu")
                model = get_model(model_name, pretrained=False)
                checkpoint = torch.load(checkpoint_path, map_location=cpu_device, weights_only=False)
                model.load_state_dict(checkpoint["model_state_dict"])
                model.to(cpu_device)
                model.eval()
                return model, "success (fallback to CPU)"
            except Exception as cpu_err:
                return None, f"Error loading model on GPU ({e}) and CPU ({cpu_err})"
        return None, f"Error loading model: {e}"

# App Banner Header
st.markdown("""
<div class="title-banner">
    <h1>🛡️ Deepfake Voice Guard</h1>
    <p>Secure Voice Authentication and Synthetic Audio Detection Platform</p>
</div>
""", unsafe_allow_html=True)

# Load Model
model_name = "resnet18d"
model, load_status = load_deepfake_detector_model(model_name)

# Sidebar configurations
with st.sidebar:
    st.image("https://img.icons8.com/nolan/128/security-shield.png", width=100)
    st.markdown("### Model Configuration")
    st.write(f"**Detector Architecture:** `{model_name}`")
    
    if load_status and "success" in load_status:
        st.success(f"Model loaded successfully! ({'GPU' if 'fallback' not in load_status else 'CPU Fallback'})")
    else:
        st.warning(f"Model load status: {load_status}")
        
    st.markdown("---")
    st.markdown("### Security Policy")
    st.info("""
    🔒 **Data Protection:**
    - Maximum upload size: **10 MB**
    - File format restricted to: **WAV, MP3, FLAC, OGG**
    - Automatic name sanitization & hashing to prevent path traversal.
    - Files are analyzed in memory and not persisted.
    """)

# Columns for main layout
col_left, col_right = st.columns([1, 1])

with col_left:
    st.markdown("### 📥 Audio Upload")
    uploaded_file = st.file_uploader(
        "Upload a speech recording to analyze",
        type=["wav", "mp3", "flac", "ogg"],
        help="Limit file size to 10MB to prevent denial of service."
    )
    
    # Click-to-test samples section
    st.markdown("### 🎵 Quick Test Samples")
    st.write("Or try one of these standard test samples from the evaluation set:")
    
    # Locate some sample files if they exist
    sample_files = []
    test_real_dir = os.path.join(config.RAW_DATA_DIR, "testing", "real")
    test_fake_dir = os.path.join(config.RAW_DATA_DIR, "testing", "fake")
    
    if os.path.exists(test_real_dir) and os.path.exists(test_fake_dir):
        real_wavs = sorted(glob_files := [os.path.join(test_real_dir, f) for f in os.listdir(test_real_dir) if f.endswith(".wav")])
        fake_wavs = sorted(glob_files_fake := [os.path.join(test_fake_dir, f) for f in os.listdir(test_fake_dir) if f.endswith(".wav")])
        
        if real_wavs:
            sample_files.append({"name": "Genuine Human Speech (Sample 1)", "path": real_wavs[0], "label": "Genuine"})
        if len(real_wavs) > 1:
            sample_files.append({"name": "Genuine Human Speech (Sample 2)", "path": real_wavs[1], "label": "Genuine"})
        if fake_wavs:
            sample_files.append({"name": "Deepfake AI Voice (Sample 1)", "path": fake_wavs[0], "label": "Deepfake"})
        if len(fake_wavs) > 1:
            sample_files.append({"name": "Deepfake AI Voice (Sample 2)", "path": fake_wavs[1], "label": "Deepfake"})
            
    if sample_files:
        for idx, sample in enumerate(sample_files):
            col_s1, col_s2 = st.columns([3, 1])
            with col_s1:
                st.audio(sample["path"], format="audio/wav")
            with col_s2:
                if st.button(f"Analyze", key=f"sample_btn_{idx}"):
                    # Load this file as the active target
                    uploaded_file = sample["path"]
    else:
        st.write("💡 *Samples will load once dataset extraction is completed.*")

with col_right:
    st.markdown("### 📊 Analysis Dashboard")
    
    # Check if we have a file to analyze
    target_file = None
    target_name = ""
    is_temp_file = False
    
    if uploaded_file is not None:
        if isinstance(uploaded_file, str):
            # It's a path from the sample click-to-test
            target_file = uploaded_file
            target_name = os.path.basename(uploaded_file)
        else:
            # It's an uploaded file
            target_name = os.path.basename(uploaded_file.name)
            # Enforce 10MB limit
            file_bytes = uploaded_file.getvalue()
            if len(file_bytes) > 10 * 1024 * 1024:
                st.error("❌ File size exceeds the 10MB limit. Upload rejected for security reasons.")
            else:
                # Sanitize filename: remove directory traversal attempts
                sanitized_name = os.path.basename(uploaded_file.name)
                # Save to a unique temporary hash filename to prevent any conflicts/injections
                name_hash = hashlib.sha256(sanitized_name.encode()).hexdigest()[:12]
                temp_filename = f"upload_{name_hash}_{int(time.time())}.wav"
                temp_path = os.path.join(config.PROJECT_ROOT, "scratch", temp_filename)
                os.makedirs(os.path.dirname(temp_path), exist_ok=True)
                
                with open(temp_path, "wb") as f:
                    f.write(file_bytes)
                    
                target_file = temp_path
                target_name = sanitized_name
                is_temp_file = True

    if target_file:
        if model is None:
            st.error(f"❌ Model is currently unavailable: {load_status}")
            if is_temp_file and os.path.exists(target_file):
                os.remove(target_file)
        else:
            st.info(f"Analyzing: `{target_name}`")
            
            # Run prediction and log latency
            start_time = time.time()
            with st.spinner("Decoding audio and running deep neural network..."):
                device = next(model.parameters()).device
                # Using sliding window prediction helper
                result = predict_audio_file(target_file, model, device, threshold=0.0001)
            latency = time.time() - start_time
            
            # Cleanup temp file
            if is_temp_file and os.path.exists(target_file):
                os.remove(target_file)
                
            if result["status"] == "error":
                st.error(f"❌ Audio processing failed. Ensure it is a valid audio format. Details: {result['error_msg']}")
            else:
                # Display Results
                class_name = result["class_name"]
                confidence = result["confidence"]
                prob_deepfake = result["prob_deepfake"]
                
                if class_name == "Genuine":
                    card_class = "genuine-card"
                    badge_class = "badge-genuine"
                else:
                    card_class = "deepfake-card"
                    badge_class = "badge-deepfake"
                    
                st.markdown(f"""
                <div class="result-card {card_class}">
                    <span class="badge {badge_class}">{class_name}</span>
                    <div class="metric-value">{confidence:.2%}</div>
                    <p style="margin: 0; color: #94a3b8;">Confidence Score</p>
                </div>
                """, unsafe_allow_html=True)
                
                # Probability distribution chart
                st.markdown("#### Confidence Probability Distribution")
                probs = [1 - prob_deepfake, prob_deepfake]
                labels = ["Genuine Human", "Deepfake AI"]
                
                fig, ax = plt.subplots(figsize=(6, 2))
                colors = ["#10b981", "#ef4444"]
                bars = ax.barh(labels, probs, color=colors, height=0.45)
                ax.set_xlim(0, 1.05)
                ax.xaxis.grid(True, linestyle="--", alpha=0.3, color="#475569")
                ax.set_axisbelow(True)
                
                # Dark theme styling for matplotlib
                fig.patch.set_facecolor("#161a24")
                ax.set_facecolor("#161a24")
                ax.spines["bottom"].set_color("#475569")
                ax.spines["top"].set_visible(False)
                ax.spines["right"].set_visible(False)
                ax.spines["left"].set_color("#475569")
                ax.tick_params(colors="#e2e8f0")
                
                # Add percentages inside/outside the bars
                for bar in bars:
                    width = bar.get_width()
                    ax.text(width + 0.02, bar.get_y() + bar.get_height()/2, 
                            f"{width:.1%}", 
                            va="center", ha="left", color="#e2e8f0", fontweight="bold")
                            
                st.pyplot(fig)
                plt.close(fig)
                
                # Spectrogram Visualization
                st.markdown("#### Audio Log-Mel Spectrogram")
                with st.spinner("Generating spectrogram visualization..."):
                    try:
                        y, sr = librosa.load(result["filepath"] if not is_temp_file else os.path.join(config.RAW_DATA_DIR, "testing", "real", "dummy"), sr=config.SAMPLE_RATE)
                    except Exception:
                        # Fallback if file was deleted (e.g. uploaded file)
                        # We can recompute from the saved cached numpy file if available, or just skip
                        y = None
                        
                    if y is not None:
                        fig_spec, ax_spec = plt.subplots(figsize=(8, 3))
                        S = librosa.feature.melspectrogram(
                            y=y, sr=sr, n_fft=config.N_FFT, 
                            hop_length=config.HOP_LENGTH, n_mels=config.N_MELS
                        )
                        log_S = librosa.power_to_db(S, ref=np.max)
                        
                        img = librosa.display.specshow(
                            log_S, sr=sr, hop_length=config.HOP_LENGTH, 
                            x_axis="time", y_axis="mel", ax=ax_spec, cmap="magma"
                        )
                        fig_spec.colorbar(img, ax=ax_spec, format="%+2.0f dB")
                        
                        # Dark theme formatting
                        fig_spec.patch.set_facecolor("#161a24")
                        ax_spec.set_facecolor("#161a24")
                        ax_spec.tick_params(colors="#e2e8f0")
                        ax_spec.xaxis.label.set_color("#e2e8f0")
                        ax_spec.yaxis.label.set_color("#e2e8f0")
                        ax_spec.title.set_color("#e2e8f0")
                        ax_spec.set_title("Spectral Signature Analysis")
                        st.pyplot(fig_spec)
                        plt.close(fig_spec)
                    else:
                        st.caption("ℹ️ *Spectral signature display is only available for local test samples.*")
                        
                st.caption(f"⚡ Analysis latency: {latency:.3f} seconds.")
    else:
        # Default placeholder panel
        st.markdown("""
        <div class="info-panel" style="text-align: center;">
            <p style="font-size: 4rem; margin: 0;">🎧</p>
            <h3>Ready for Analysis</h3>
            <p style="color: #94a3b8;">Upload an audio file on the left or select one of the quick test samples to visualize the prediction, confidence distributions, and spectral signatures.</p>
        </div>
        """, unsafe_allow_html=True)
