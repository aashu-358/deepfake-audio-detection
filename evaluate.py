import os
import argparse
import json
import csv
import numpy as np
import torch
from tqdm import tqdm

import src.config as config
from src.model import get_model
from src.utils import set_seed, compute_all_metrics, plot_confusion_matrix, plot_roc_curve
from src.dataset import DeepfakeAudioDataset
from src.predict_helper import predict_spectrogram

def main():
    parser = argparse.ArgumentParser(description="Evaluate Deepfake Audio Detection Model")
    parser.add_argument("--model", type=str, default="resnet18d", choices=["cnn", "resnet18d", "efficientnet_b0"],
                        help="Model architecture to evaluate")
    parser.add_argument("--checkpoint", type=str, default=None,
                        help="Path to the model checkpoint. If not set, defaults to best checkpoint in checkpoints/")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu",
                        help="Device to use for evaluation")
    parser.add_argument("--num_workers", type=int, default=8, help="Number of data loader workers")
    
    args = parser.parse_args()
    
    device = torch.device(args.device)
    
    # Resolve checkpoint path
    checkpoint_path = args.checkpoint
    if not checkpoint_path:
        checkpoint_path = os.path.join(config.CHECKPOINT_DIR, f"best_model_{args.model}.pt")
        
    print(f"Evaluation Config: Model={args.model}, Checkpoint={checkpoint_path}, Device={device}")
    
    if not os.path.exists(checkpoint_path):
        print(f"Error: Checkpoint file not found at {checkpoint_path}")
        return
        
    # Set seed
    set_seed(config.SEED)
    
    # Load testing dataset
    print("Loading test dataset...")
    # Using cache=True for test dataset as well to speed up future runs if any
    test_dataset = DeepfakeAudioDataset(split="testing", cache=True, is_train=False)
    print(f"Loaded {len(test_dataset)} test samples.")
    
    # Load model
    print("Loading model and checkpoint...")
    model = get_model(args.model, pretrained=False).to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    
    # Collect predictions
    all_probs = []
    all_labels = []
    
    print("Running inference on test dataset...")
    # To run true sliding window on test dataset, we will load full specs and apply predict_spectrogram helper
    # We do not use Dataloader directly here because we want sliding window on raw full-length spectrograms
    for filepath, label in tqdm(test_dataset.files, desc="Test Files"):
        # We can load computed spectrogram directly
        # Let's check if cached
        from src.dataset import get_cache_path, load_audio_and_compute_spec
        cache_path = get_cache_path(filepath, config.CACHE_DIR, config.RAW_DATA_DIR)
        
        if os.path.exists(cache_path):
            spec = np.load(cache_path)
        else:
            spec = load_audio_and_compute_spec(filepath)
            np.save(cache_path, spec)
            
        prob, _ = predict_spectrogram(spec, model, device)
        all_probs.append(prob)
        all_labels.append(label)
        
    # Calculate metrics with a default 0.5 threshold first
    print("\nCalculating metrics...")
    metrics_05 = compute_all_metrics(all_labels, all_probs, threshold=0.5)
    
    # Optimal threshold is the threshold where EER occurs
    optimal_threshold = metrics_05["eer_threshold"]
    metrics_opt = compute_all_metrics(all_labels, all_probs, threshold=optimal_threshold)
    
    print("\n" + "="*50)
    print("TEST EVALUATION REPORT")
    print("="*50)
    print(f"Equal Error Rate (EER):           {metrics_opt['eer']:.4%} (Threshold: {optimal_threshold:.4f})")
    print(f"Overall Accuracy (at 0.5):        {metrics_05['accuracy']:.4%}")
    print(f"Overall Accuracy (at opt thresh): {metrics_opt['accuracy']:.4%}")
    print(f"F1-Score (at opt thresh):         {metrics_opt['f1_score']:.4%}")
    print(f"Genuine Class Accuracy (Recall):  {metrics_opt['genuine_accuracy']:.4%}")
    print(f"Deepfake Class Accuracy:          {metrics_opt['deepfake_accuracy']:.4%}")
    print("\nConfusion Matrix (at opt thresh):")
    print(f"  True Genuine:  {metrics_opt['tn']} | False Deepfake: {metrics_opt['fp']}")
    print(f"  False Genuine: {metrics_opt['fn']} | True Deepfake:  {metrics_opt['tp']}")
    print("="*50)
    
    # Save plots
    cm_path = os.path.join(config.FIGURES_DIR, f"confusion_matrix_{args.model}.png")
    roc_path = os.path.join(config.FIGURES_DIR, f"roc_{args.model}.png")
    
    print(f"Saving plots to {config.FIGURES_DIR}...")
    plot_confusion_matrix(metrics_opt["confusion_matrix"], cm_path)
    plot_roc_curve(all_labels, all_probs, metrics_opt["eer"], roc_path)
    
    # Save metrics CSV
    csv_path = os.path.join(config.OUTPUT_DIR, f"metrics_{args.model}.csv")
    print(f"Saving metrics to {csv_path}...")
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["metric", "value_at_0.5", "value_at_opt_threshold"])
        for k in ["accuracy", "f1_score", "genuine_accuracy", "deepfake_accuracy", "eer"]:
            writer.writerow([k, metrics_05[k], metrics_opt[k]])
        writer.writerow(["optimal_threshold", 0.5, optimal_threshold])
        writer.writerow(["tn", metrics_05["tn"], metrics_opt["tn"]])
        writer.writerow(["fp", metrics_05["fp"], metrics_opt["fp"]])
        writer.writerow(["fn", metrics_05["fn"], metrics_opt["fn"]])
        writer.writerow(["tp", metrics_05["tp"], metrics_opt["tp"]])
        
    # Save full JSON report
    report = {
        "model_name": args.model,
        "checkpoint": checkpoint_path,
        "metrics_at_0.5": {k: float(metrics_05[k]) if isinstance(metrics_05[k], (np.floating, float)) else int(metrics_05[k]) for k in ["accuracy", "f1_score", "genuine_accuracy", "deepfake_accuracy", "eer", "tn", "fp", "fn", "tp"]},
        "metrics_at_opt_threshold": {k: float(metrics_opt[k]) if isinstance(metrics_opt[k], (np.floating, float)) else int(metrics_opt[k]) for k in ["accuracy", "f1_score", "genuine_accuracy", "deepfake_accuracy", "eer", "tn", "fp", "fn", "tp"]},
        "optimal_threshold": float(optimal_threshold)
    }
    
    report_path = os.path.join(config.OUTPUT_DIR, f"performance_report_{args.model}.json")
    with open(report_path, "w") as f:
        json.dump(report, f, indent=4)
        
    print("Evaluation completed successfully.")

if __name__ == "__main__":
    main()
