import os
import numpy as np
import torch
import librosa
import src.config as config
from src.dataset import load_audio_and_compute_spec

def predict_spectrogram(spec, model, device):
    """
    Run sliding window inference on a precomputed spectrogram.
    spec shape: [F, T] (typically [128, T])
    """
    model.eval()
    
    n_mels, T = spec.shape
    target_len = int(config.DURATION * config.SAMPLE_RATE / config.HOP_LENGTH)
    hop_len = target_len // 2  # 50% overlap
    
    # Extract windows
    windows = []
    if T <= target_len:
        pad_len = target_len - T
        spec_padded = np.pad(spec, ((0, 0), (0, pad_len)), mode="constant", constant_values=-80.0)
        windows.append(spec_padded)
    else:
        start = 0
        while start + target_len <= T:
            windows.append(spec[:, start : start + target_len])
            start += hop_len
        # Ensure the end of the audio is covered
        if start < T and start - hop_len + target_len < T:
            windows.append(spec[:, T - target_len : T])
            
    # Run model on each window
    probs = []
    with torch.no_grad():
        for win in windows:
            # Add batch and channel dimensions: [1, 1, F, T]
            win_tensor = torch.from_numpy(win).float().unsqueeze(0).unsqueeze(0).to(device)
            logits = model(win_tensor)
            prob = torch.sigmoid(logits).item()
            probs.append(prob)
            
    # Average probabilities
    avg_prob = np.mean(probs)
    return avg_prob, probs

def predict_audio_file(filepath, model, device, threshold=0.0001):
    """
    Load an audio file, compute spectrogram, run sliding window, and return classification.
    """
    try:
        # Load audio and compute Log-Mel spec
        spec = load_audio_and_compute_spec(filepath)
        
        # Run inference
        avg_prob, probs = predict_spectrogram(spec, model, device)
        
        # Predict class label: Genuine = 0, Deepfake = 1
        pred_label = 1 if avg_prob >= threshold else 0
        class_name = "Deepfake" if pred_label == 1 else "Genuine"
        
        # Normalized confidence score relative to threshold
        if pred_label == 1:
            # Map [threshold, 1.0] -> [0.5, 1.0]
            if 1.0 - threshold > 0:
                confidence = 0.5 + 0.5 * (avg_prob - threshold) / (1.0 - threshold)
            else:
                confidence = 1.0
        else:
            # Map [0.0, threshold] -> [1.0, 0.5]
            if threshold > 0:
                confidence = 0.5 + 0.5 * (threshold - avg_prob) / threshold
            else:
                confidence = 1.0
        
        return {
            "filepath": filepath,
            "filename": os.path.basename(filepath),
            "prob_deepfake": avg_prob,
            "label_id": pred_label,
            "class_name": class_name,
            "confidence": confidence,
            "window_probs": probs,
            "status": "success"
        }
    except Exception as e:
        return {
            "filepath": filepath,
            "filename": os.path.basename(filepath),
            "status": "error",
            "error_msg": str(e)
        }
