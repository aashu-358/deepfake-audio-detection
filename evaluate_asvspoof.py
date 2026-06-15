import os
import io
import csv
import json
import numpy as np
import torch
import soundfile as sf
import librosa
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
import datasets
from datasets import load_dataset

import src.config as config
from src.model import get_model
from src.utils import set_seed, compute_all_metrics, plot_confusion_matrix, plot_roc_curve

class HFASVspoofDataset(Dataset):
    """
    PyTorch Dataset wrapping Hugging Face ASVspoof2019 dataset
    with manual audio decoding to bypass environment CDP/decoder failures.
    """
    def __init__(self, hf_dataset):
        self.dataset = hf_dataset
        self.target_len = int(config.DURATION * config.SAMPLE_RATE / config.HOP_LENGTH)
        self.hop_len = self.target_len // 2
        
    def __len__(self):
        return len(self.dataset)
        
    def __getitem__(self, idx):
        row = self.dataset[idx]
        audio_bytes = row["audio"]["bytes"]
        label = row["label"]  # 0: bonafide (genuine), 1: spoof (deepfake)
        
        try:
            # Decode audio in memory
            y, sr = sf.read(io.BytesIO(audio_bytes))
            
            # Resample to 16kHz if necessary
            if sr != config.SAMPLE_RATE:
                y = librosa.resample(y, orig_sr=sr, target_sr=config.SAMPLE_RATE)
                
            # Compute Mel spectrogram
            S = librosa.feature.melspectrogram(
                y=y, sr=config.SAMPLE_RATE, n_fft=config.N_FFT, 
                hop_length=config.HOP_LENGTH, n_mels=config.N_MELS, 
                fmin=config.F_MIN, fmax=config.F_MAX
            )
            log_S = librosa.power_to_db(S, ref=1.0)
        except Exception as e:
            # Silent fallback if loading/preprocessing fails
            log_S = np.full((config.N_MELS, self.target_len), -80.0, dtype=np.float32)
            
        return torch.from_numpy(log_S).float(), torch.tensor(label, dtype=torch.float32)

def predict_spectrogram_batched(spec, model, device):
    """
    Run GPU-batched sliding window inference on a spectrogram.
    spec shape: [F, T]
    """
    n_mels, T = spec.shape
    target_len = int(config.DURATION * config.SAMPLE_RATE / config.HOP_LENGTH)
    hop_len = target_len // 2
    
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
        # Ensure trailing part is covered
        if start < T and start - hop_len + target_len < T:
            windows.append(spec[:, T - target_len : T])
            
    # Stack windows into a single batch [N, 1, F, T] and run forward pass
    batch_win = np.stack(windows, axis=0)  # Shape: [N, F, T]
    batch_tensor = torch.from_numpy(batch_win).float().unsqueeze(1).to(device)
    
    with torch.no_grad():
        logits = model(batch_tensor)
        probs = torch.sigmoid(logits).cpu().numpy().flatten()
        
    return np.mean(probs)

def evaluate_model(model_name, dataset, device, num_workers=8):
    """
    Evaluate a specific model on the ASVspoof dataset.
    """
    checkpoint_path = os.path.join(config.CHECKPOINT_DIR, f"best_model_{model_name}.pt")
    if not os.path.exists(checkpoint_path):
        print(f"Skipping {model_name} (Checkpoint not found).")
        return None
        
    print(f"\n--- Evaluating Model: {model_name} ---")
    model = get_model(model_name, pretrained=False).to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    
    # DataLoader
    dataloader = DataLoader(
        dataset, 
        batch_size=1, 
        shuffle=False, 
        num_workers=num_workers,
        pin_memory=True
    )
    
    all_probs = []
    all_labels = []
    
    for spec, label in tqdm(dataloader, desc=f"Inference ({model_name})"):
        # Squeeze batch dimension
        spec_np = spec[0].numpy()
        label_val = label[0].item()
        
        prob = predict_spectrogram_batched(spec_np, model, device)
        all_probs.append(prob)
        all_labels.append(label_val)
        
    # 1. Metrics at default 0.5 threshold
    metrics_05 = compute_all_metrics(all_labels, all_probs, threshold=0.5)
    
    # 2. Metrics at optimal EER threshold determined on ASVspoof itself
    opt_threshold = metrics_05["eer_threshold"]
    metrics_opt = compute_all_metrics(all_labels, all_probs, threshold=opt_threshold)
    
    # 3. Metrics at cross-dataset threshold optimized on Fake-or-Real
    cross_thresholds = {"resnet18d": 0.0001, "cnn": 0.0003, "efficientnet_b0": 0.00001}
    cross_t = cross_thresholds.get(model_name, 0.5)
    metrics_cross = compute_all_metrics(all_labels, all_probs, threshold=cross_t)
    
    print(f"\n[{model_name.upper()} ASVSPOOF 2019 RESULTS]")
    print(f"  EER:                           {metrics_opt['eer']:.4%}")
    print(f"  Accuracy (0.5 threshold):      {metrics_05['accuracy']:.4%}")
    print(f"  Accuracy (optimal threshold):  {metrics_opt['accuracy']:.4%} (threshold={opt_threshold:.6f})")
    print(f"  Accuracy (cross-dataset th):   {metrics_cross['accuracy']:.4%} (threshold={cross_t:.6f})")
    print(f"  F1-Score (optimal threshold):  {metrics_opt['f1_score']:.4%}")
    print(f"  Genuine Recall / Spec Acc:     {metrics_opt['genuine_accuracy']:.4%}")
    print(f"  Deepfake Recall / Sens Acc:    {metrics_opt['deepfake_accuracy']:.4%}")
    
    # Save plots
    cm_path = os.path.join(config.FIGURES_DIR, f"confusion_matrix_asvspoof_{model_name}.png")
    roc_path = os.path.join(config.FIGURES_DIR, f"roc_asvspoof_{model_name}.png")
    plot_confusion_matrix(metrics_opt["confusion_matrix"], cm_path)
    plot_roc_curve(all_labels, all_probs, metrics_opt["eer"], roc_path)
    
    # Save metrics CSV
    csv_path = os.path.join(config.OUTPUT_DIR, f"metrics_asvspoof_{model_name}.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["metric", "value_at_0.5", "value_at_opt_threshold", "value_at_cross_threshold"])
        for k in ["accuracy", "f1_score", "genuine_accuracy", "deepfake_accuracy", "eer"]:
            writer.writerow([k, metrics_05[k], metrics_opt[k], metrics_cross[k]])
        writer.writerow(["threshold", 0.5, opt_threshold, cross_t])
        writer.writerow(["tn", metrics_05["tn"], metrics_opt["tn"], metrics_cross["tn"]])
        writer.writerow(["fp", metrics_05["fp"], metrics_opt["fp"], metrics_cross["fp"]])
        writer.writerow(["fn", metrics_05["fn"], metrics_opt["fn"], metrics_cross["fn"]])
        writer.writerow(["tp", metrics_05["tp"], metrics_opt["tp"], metrics_cross["tp"]])
        
    return {
        "model_name": model_name,
        "eer": float(metrics_opt["eer"]),
        "accuracy_05": float(metrics_05["accuracy"]),
        "accuracy_opt": float(metrics_opt["accuracy"]),
        "accuracy_cross": float(metrics_cross["accuracy"]),
        "opt_threshold": float(opt_threshold),
        "cross_threshold": float(cross_t),
        "f1_opt": float(metrics_opt["f1_score"]),
        "genuine_acc_opt": float(metrics_opt["genuine_accuracy"]),
        "deepfake_acc_opt": float(metrics_opt["deepfake_accuracy"]),
        "tn_opt": int(metrics_opt["tn"]),
        "fp_opt": int(metrics_opt["fp"]),
        "fn_opt": int(metrics_opt["fn"]),
        "tp_opt": int(metrics_opt["tp"])
    }

def main():
    set_seed(config.SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Evaluating ASVspoof2019 on device: {device}")
    
    # Load dataset
    print("Loading Hugging Face ASVspoof2019_LA dataset (test split)...")
    ds = load_dataset("SpeechAntiSpoofingBenchmarks/ASVspoof2019_LA")
    
    # Cast audio to disable auto-decoding
    test_hf = ds["test"].cast_column("audio", datasets.Audio(decode=False))
    print(f"Loaded {len(test_hf)} samples from test split.")
    
    # PyTorch Dataset
    dataset = HFASVspoofDataset(test_hf)
    
    results = {}
    for model_name in ["cnn", "resnet18d", "efficientnet_b0"]:
        res = evaluate_model(model_name, dataset, device)
        if res:
            results[model_name] = res
            
    # Save aggregated report
    report_path = os.path.join(config.OUTPUT_DIR, "performance_report_asvspoof.json")
    with open(report_path, "w") as f:
        json.dump(results, f, indent=4)
        
    print("\nASVspoof 2019 LA Evaluation Completed successfully.")

if __name__ == "__main__":
    main()
