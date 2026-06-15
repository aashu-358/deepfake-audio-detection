import os
import json
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

import src.config as config
from src.utils import set_seed, compute_all_metrics
from src.dataset import DeepfakeAudioDataset
from src.model import get_model

def train_one_epoch(model, dataloader, criterion, optimizer, scaler, scheduler, device):
    model.train()
    running_loss = 0.0
    all_preds = []
    all_labels = []
    
    for batch_spec, batch_labels in tqdm(dataloader, desc="Training Batches", leave=False):
        batch_spec = batch_spec.to(device)
        batch_labels = batch_labels.to(device).unsqueeze(1) # shape: [B, 1]
        
        optimizer.zero_grad()
        
        # Mixed precision forward pass
        with torch.amp.autocast(device_type="cuda" if "cuda" in str(device) else "cpu"):
            logits = model(batch_spec)
            loss = criterion(logits, batch_labels)
            
        # Scaler step
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        
        scheduler.step()
        
        running_loss += loss.item() * batch_spec.size(0)
        
        probs = torch.sigmoid(logits).detach().cpu().numpy()
        all_preds.extend(probs.flatten())
        all_labels.extend(batch_labels.cpu().numpy().flatten())
        
    epoch_loss = running_loss / len(dataloader.dataset)
    return epoch_loss, all_labels, all_preds

def validate(model, dataloader, criterion, device):
    model.eval()
    running_loss = 0.0
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for batch_spec, batch_labels in tqdm(dataloader, desc="Validation Batches", leave=False):
            batch_spec = batch_spec.to(device)
            batch_labels = batch_labels.to(device).unsqueeze(1)
            
            with torch.amp.autocast(device_type="cuda" if "cuda" in str(device) else "cpu"):
                logits = model(batch_spec)
                loss = criterion(logits, batch_labels)
                
            running_loss += loss.item() * batch_spec.size(0)
            
            probs = torch.sigmoid(logits).cpu().numpy()
            all_preds.extend(probs.flatten())
            all_labels.extend(batch_labels.cpu().numpy().flatten())
            
    val_loss = running_loss / len(dataloader.dataset)
    return val_loss, all_labels, all_preds

def main():
    parser = argparse.ArgumentParser(description="Train Deepfake Audio Detection Model")
    parser.add_argument("--model", type=str, default="cnn", choices=["cnn", "resnet18d", "efficientnet_b0"],
                        help="Model architecture to train")
    parser.add_argument("--epochs", type=str, default=str(config.NUM_EPOCHS), help="Number of training epochs")
    parser.add_argument("--batch_size", type=str, default=str(config.BATCH_SIZE), help="Batch size")
    parser.add_argument("--lr", type=str, default=str(config.LEARNING_RATE), help="Learning rate")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu",
                        help="Device to use for training")
    parser.add_argument("--no_cache", action="store_true", help="Disable spectrogram caching")
    parser.add_argument("--num_workers", type=int, default=8, help="Number of data loader workers")
    
    args = parser.parse_args()
    
    epochs = int(args.epochs)
    batch_size = int(args.batch_size)
    lr = float(args.lr)
    use_cache = not args.no_cache
    device = torch.device(args.device)
    
    print(f"Training Config: Model={args.model}, Epochs={epochs}, BatchSize={batch_size}, LR={lr}, Device={device}, Cache={use_cache}")
    
    # Set random seeds
    set_seed(config.SEED)
    
    # Initialize datasets
    print("Initializing datasets...")
    train_dataset = DeepfakeAudioDataset(split="training", cache=use_cache, is_train=True)
    val_dataset = DeepfakeAudioDataset(split="validation", cache=use_cache, is_train=False)
    
    print(f"Training samples: {len(train_dataset)}, Validation samples: {len(val_dataset)}")
    
    # Data Loaders
    train_loader = DataLoader(
        train_dataset, 
        batch_size=batch_size, 
        shuffle=True, 
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=(args.num_workers > 0)
    )
    val_loader = DataLoader(
        val_dataset, 
        batch_size=batch_size, 
        shuffle=False, 
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=(args.num_workers > 0)
    )
    
    # Compute class weights for loss (though expected to be ~1.0)
    num_fake = sum(1 for _, label in train_dataset.files if label == 1)
    num_real = sum(1 for _, label in train_dataset.files if label == 0)
    pos_weight = torch.tensor([num_real / max(num_fake, 1)], dtype=torch.float32).to(device)
    print(f"Class counts - Real: {num_real}, Fake: {num_fake}. Pos weight: {pos_weight.item():.4f}")
    
    # Initialize model
    print(f"Creating model: {args.model}...")
    model = get_model(args.model, pretrained=True).to(device)
    
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=config.WEIGHT_DECAY)
    
    # Learning rate scheduler (OneCycleLR)
    total_steps = len(train_loader) * epochs
    scheduler = optim.lr_scheduler.OneCycleLR(
        optimizer, 
        max_lr=lr, 
        total_steps=total_steps,
        pct_start=0.3,
        anneal_strategy="cos"
    )
    
    # AMP Scaler
    scaler = torch.amp.GradScaler()
    
    # TensorBoard Writer
    tb_log_dir = os.path.join(config.OUTPUT_DIR, "logs", args.model)
    writer = SummaryWriter(log_dir=tb_log_dir)
    
    # Track metrics
    history = {
        "train_loss": [],
        "val_loss": [],
        "val_accuracy": [],
        "val_eer": [],
        "val_f1": []
    }
    
    best_val_eer = float("inf")
    
    print("Starting training loop...")
    for epoch in range(1, epochs + 1):
        print(f"\n--- Epoch {epoch}/{epochs} ---")
        
        # Train
        train_loss, train_labels, train_probs = train_one_epoch(
            model, train_loader, criterion, optimizer, scaler, scheduler, device
        )
        train_metrics = compute_all_metrics(train_labels, train_probs)
        
        # Validate
        val_loss, val_labels, val_probs = validate(
            model, val_loader, criterion, device
        )
        val_metrics = compute_all_metrics(val_labels, val_probs)
        
        # Logging
        print(f"Train Loss: {train_loss:.4f} | Train Acc: {train_metrics['accuracy']:.2%} | Train EER: {train_metrics['eer']:.2%}")
        print(f"Val Loss:   {val_loss:.4f} | Val Acc:   {val_metrics['accuracy']:.2%} | Val EER:   {val_metrics['eer']:.2%} | Val F1: {val_metrics['f1_score']:.2%}")
        
        # Write to TensorBoard
        writer.add_scalar("Loss/Train", train_loss, epoch)
        writer.add_scalar("Loss/Val", val_loss, epoch)
        writer.add_scalar("Accuracy/Train", train_metrics["accuracy"], epoch)
        writer.add_scalar("Accuracy/Val", val_metrics["accuracy"], epoch)
        writer.add_scalar("EER/Train", train_metrics["eer"], epoch)
        writer.add_scalar("EER/Val", val_metrics["eer"], epoch)
        writer.add_scalar("F1/Val", val_metrics["f1_score"], epoch)
        writer.add_scalar("LR", optimizer.param_groups[0]["lr"], epoch)
        
        # Append history
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_accuracy"].append(val_metrics["accuracy"])
        history["val_eer"].append(val_metrics["eer"])
        history["val_f1"].append(val_metrics["f1_score"])
        
        # Checkpoint: Save best model based on validation EER
        if val_metrics["eer"] < best_val_eer:
            best_val_eer = val_metrics["eer"]
            best_model_path = os.path.join(config.CHECKPOINT_DIR, f"best_model_{args.model}.pt")
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_eer": best_val_eer,
                "val_metrics": val_metrics,
                "model_name": args.model
            }, best_model_path)
            print(f"New best checkpoint saved with Val EER: {best_val_eer:.2%}")
            
        # Save last checkpoint
        last_model_path = os.path.join(config.CHECKPOINT_DIR, f"last_model_{args.model}.pt")
        torch.save({
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "val_eer": val_metrics["eer"],
            "model_name": args.model
        }, last_model_path)
        
        # Save history to JSON
        history_path = os.path.join(config.CHECKPOINT_DIR, f"training_history_{args.model}.json")
        with open(history_path, "w") as f:
            json.dump(history, f, indent=4)
            
    writer.close()
    print("\nTraining complete!")
    print(f"Best Validation EER achieved: {best_val_eer:.2%}")

if __name__ == "__main__":
    main()
