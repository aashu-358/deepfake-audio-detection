#!/usr/bin/env python
import os
import argparse
import torch
import sys

# Ensure project root is in the path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import src.config as config
from src.model import get_model
from src.predict_helper import predict_audio_file

def main():
    parser = argparse.ArgumentParser(description="Inference CLI for Deepfake Audio Detection")
    parser.add_argument("audio_path", type=str, help="Path to the audio file to test")
    parser.add_argument("--model", type=str, default="resnet18d", choices=["cnn", "resnet18d", "efficientnet_b0"],
                        help="Model architecture used for the checkpoint")
    parser.add_argument("--checkpoint", type=str, default=None,
                        help="Path to the model checkpoint. If not set, defaults to best checkpoint in checkpoints/")
    parser.add_argument("--threshold", type=float, default=0.0001,
                        help="Classification threshold (default: 0.0001)")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu",
                        help="Device to run inference on (cuda or cpu)")
    
    args = parser.parse_args()
    
    # Resolve checkpoint path
    checkpoint_path = args.checkpoint
    if not checkpoint_path:
        checkpoint_path = os.path.join(config.CHECKPOINT_DIR, f"best_model_{args.model}.pt")
        
    if not os.path.exists(checkpoint_path):
        print(f"Error: Checkpoint file not found at {checkpoint_path}")
        print("Please train a model first or provide a valid --checkpoint path.")
        sys.exit(1)
        
    if not os.path.exists(args.audio_path):
        print(f"Error: Audio file not found at {args.audio_path}")
        sys.exit(1)
        
    # Load model
    device = torch.device(args.device)
    print(f"Loading model '{args.model}' on {device}...")
    model = get_model(args.model, pretrained=False)
    
    try:
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model_state_dict"])
        model.to(device)
        model.eval()
        print(f"Loaded checkpoint from epoch {checkpoint.get('epoch', 'unknown')} with Val EER: {checkpoint.get('val_eer', 0.0):.2%}")
    except Exception as e:
        print(f"Error loading checkpoint: {e}")
        sys.exit(1)
        
    # Run prediction
    print(f"Analyzing audio: {args.audio_path}...")
    result = predict_audio_file(args.audio_path, model, device, threshold=args.threshold)
    
    if result["status"] == "error":
        print(f"Prediction failed: {result['error_msg']}")
        sys.exit(1)
        
    # Display results
    print("\n" + "="*50)
    print("DETECTION RESULTS")
    print("="*50)
    print(f"File:        {result['filename']}")
    print(f"Prediction:  {result['class_name']}")
    print(f"Confidence:  {result['confidence']:.2%}")
    print(f"Raw Score:   {result['prob_deepfake']:.4f} (probability of being Deepfake)")
    print("="*50)

if __name__ == "__main__":
    main()
