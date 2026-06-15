import os
import glob
import random
import hashlib
import numpy as np
import librosa
import torch
from torch.utils.data import Dataset
import src.config as config

def get_cache_path(filepath, cache_dir, raw_data_dir):
    """Generate a flat, unique cache file path for a given audio file."""
    rel_path = os.path.relpath(filepath, raw_data_dir)
    # Replace slashes and backslashes to create a flat filename
    flat_name = rel_path.replace("/", "_").replace("\\", "_") + ".npy"
    return os.path.join(cache_dir, flat_name)

def load_audio_and_compute_spec(filepath, sr=config.SAMPLE_RATE, n_fft=config.N_FFT, 
                                hop_length=config.HOP_LENGTH, n_mels=config.N_MELS, 
                                fmin=config.F_MIN, fmax=config.F_MAX):
    """Load audio and compute its Log-Mel Spectrogram."""
    # Load audio
    y, _ = librosa.load(filepath, sr=sr)
    
    # Compute Mel spectrogram
    S = librosa.feature.melspectrogram(
        y=y, sr=sr, n_fft=n_fft, hop_length=hop_length, 
        n_mels=n_mels, fmin=fmin, fmax=fmax
    )
    
    # Convert to log scale (dB)
    log_S = librosa.power_to_db(S, ref=1.0)
    
    return log_S

def apply_spec_augment(spec, num_t_masks=1, num_f_masks=1, max_t=15, max_f=15):
    """
    Apply SpecAugment (frequency and time masking) to the spectrogram.
    spec shape: [C, F, T] (usually [1, 128, 126])
    """
    _, f_bins, t_steps = spec.shape
    cloned_spec = spec.clone()
    
    # Frequency masking
    for _ in range(num_f_masks):
        f = random.randint(0, max_f)
        f0 = random.randint(0, f_bins - f)
        cloned_spec[:, f0:f0+f, :] = -80.0  # Mask with silence
        
    # Time masking
    for _ in range(num_t_masks):
        t = random.randint(0, max_t)
        t0 = random.randint(0, t_steps - t)
        cloned_spec[:, :, t0:t0+t] = -80.0  # Mask with silence
        
    return cloned_spec

class DeepfakeAudioDataset(Dataset):
    def __init__(self, split, cache=True, is_train=False):
        """
        split: 'training', 'validation', or 'testing'
        cache: whether to cache Log-Mel spectrograms to disk
        is_train: whether this dataset is used for training (enables random crop and SpecAugment)
        """
        self.split = split
        self.cache = cache
        self.is_train = is_train
        
        # Paths
        self.split_dir = os.path.join(config.RAW_DATA_DIR, split)
        
        # Target length in frames: DURATION * SAMPLE_RATE / HOP_LENGTH
        # e.g., 4.0 * 16000 / 512 = 125 frames
        self.target_len = int(config.DURATION * config.SAMPLE_RATE / config.HOP_LENGTH)
        
        # Find all files
        fake_files = glob.glob(os.path.join(self.split_dir, "fake", "*.wav"))
        real_files = glob.glob(os.path.join(self.split_dir, "real", "*.wav"))
        
        # Label mapping: Genuine (real) = 0, Deepfake (fake) = 1
        self.files = [(f, 1) for f in fake_files] + [(f, 0) for f in real_files]
        
        # Sort for determinism
        self.files.sort(key=lambda x: x[0])
        
        if len(self.files) == 0:
            print(f"Warning: No audio files found in {self.split_dir}")

    def __len__(self):
        return len(self.files)

    def crop_pad_spectrogram(self, spec):
        """
        Crop or pad spectrogram to target_len along the time axis.
        spec shape: [F, T]
        """
        n_mels, t_steps = spec.shape
        
        if t_steps > self.target_len:
            if self.is_train:
                # Random crop
                start = random.randint(0, t_steps - self.target_len)
                spec = spec[:, start:start+self.target_len]
            else:
                # Center crop
                start = (t_steps - self.target_len) // 2
                spec = spec[:, start:start+self.target_len]
        else:
            # Pad with silence (-80.0 dB)
            pad_len = self.target_len - t_steps
            spec = np.pad(spec, ((0, 0), (0, pad_len)), mode="constant", constant_values=-80.0)
            
        return spec

    def __getitem__(self, idx):
        filepath, label = self.files[idx]
        
        # Check cache first
        cached = False
        if self.cache:
            cache_path = get_cache_path(filepath, config.CACHE_DIR, config.RAW_DATA_DIR)
            if os.path.exists(cache_path):
                try:
                    spec = np.load(cache_path)
                    cached = True
                except Exception as e:
                    print(f"Error loading cache for {filepath}: {e}. Recomputing.")
                    
        if not cached:
            # Compute spectrogram
            spec = load_audio_and_compute_spec(filepath)
            if self.cache:
                cache_path = get_cache_path(filepath, config.CACHE_DIR, config.RAW_DATA_DIR)
                try:
                    np.save(cache_path, spec)
                except Exception as e:
                    print(f"Error saving cache for {filepath}: {e}")
                    
        # Apply crop/pad
        spec = self.crop_pad_spectrogram(spec)
        
        # Convert to tensor and add channel dimension [1, F, T]
        spec_tensor = torch.from_numpy(spec).float().unsqueeze(0)
        
        # Data augmentation (SpecAugment) and noise during training
        if self.is_train:
            # SpecAugment
            if random.random() < 0.5:
                spec_tensor = apply_spec_augment(spec_tensor)
            # Add small Gaussian noise
            if random.random() < 0.3:
                noise = torch.randn_like(spec_tensor) * 0.5
                spec_tensor = spec_tensor + noise
                
        return spec_tensor, torch.tensor(label, dtype=torch.float32)
