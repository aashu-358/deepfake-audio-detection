import random
import numpy as np
import torch
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_curve, auc, confusion_matrix, f1_score, accuracy_score

def set_seed(seed=42):
    """Set random seed for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def compute_eer(y_true, y_prob):
    """
    Compute Equal Error Rate (EER) and the decision threshold where EER occurs.
    Genuine = 0, Deepfake = 1.
    """
    fpr, tpr, thresholds = roc_curve(y_true, y_prob, pos_label=1)
    fnr = 1.0 - tpr
    
    # Find the index where FPR is closest to FNR
    idx = np.nanargmin(np.abs(fpr - fnr))
    eer = (fpr[idx] + fnr[idx]) / 2.0
    threshold = thresholds[idx]
    
    return eer, threshold

def compute_all_metrics(y_true, y_prob, threshold=0.5):
    """
    Compute overall accuracy, F1-score, EER, per-class accuracy, and confusion matrix.
    """
    y_true = np.array(y_true)
    y_prob = np.array(y_prob)
    y_pred = (y_prob >= threshold).astype(int)
    
    acc = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    eer, eer_thresh = compute_eer(y_true, y_prob)
    
    cm = confusion_matrix(y_true, y_pred)
    # cm format: [[TN, FP], [FN, TP]]
    # TN: Genuine predicted as Genuine (Genuine Acc = TN / (TN + FP))
    # TP: Deepfake predicted as Deepfake (Deepfake Acc = TP / (TP + FN))
    tn, fp, fn, tp = cm.ravel()
    
    genuine_acc = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    deepfake_acc = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    
    return {
        "accuracy": acc,
        "f1_score": f1,
        "eer": eer,
        "eer_threshold": eer_thresh,
        "genuine_accuracy": genuine_acc,
        "deepfake_accuracy": deepfake_acc,
        "confusion_matrix": cm,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp
    }

def plot_confusion_matrix(cm, save_path):
    """
    Plot and save confusion matrix.
    """
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Genuine", "Deepfake"],
                yticklabels=["Genuine", "Deepfake"])
    plt.ylabel("Actual Label")
    plt.xlabel("Predicted Label")
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()

def plot_roc_curve(y_true, y_prob, eer, save_path):
    """
    Plot and save ROC curve.
    """
    fpr, tpr, _ = roc_curve(y_true, y_prob, pos_label=1)
    roc_auc = auc(fpr, tpr)
    
    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, color="darkorange", lw=2, label=f"ROC curve (AUC = {roc_auc:.4f})")
    plt.plot([0, 1], [0, 1], color="navy", lw=2, linestyle="--")
    # Mark the EER point
    plt.plot(eer, 1 - eer, marker="o", color="red", label=f"EER = {eer:.2%}")
    
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("False Positive Rate (FPR)")
    plt.ylabel("True Positive Rate (TPR)")
    plt.title("Receiver Operating Characteristic (ROC) Curve")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
