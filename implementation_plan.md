# Implementation Plan - Deepfake Audio Detection (Final Approved)

Develop a robust machine learning system based on PyTorch to classify speech recordings as Genuine or Deepfake. The pipeline will utilize Log-Mel Spectrogram features and compare three architectures: a Custom 2D CNN baseline, a pretrained ResNet18d, and a pretrained EfficientNet-B0, optimized with mixed-precision, SpecAugment, and hyperparameter tuning.

## User Review Required

> [!IMPORTANT]
> **Dataset Download & New Env:** We have successfully created a dedicated conda environment `deepfake_audio` with PyTorch, CUDA 12.4, Librosa, Streamlit, and `timm`. The dataset (17.2 GB) will be downloaded via the Kaggle API, and we will extract only the `for-norm` directory.
> **Security Checklist:**
> 1. In the Streamlit app, we will enforce strict filename sanitization using `os.path.basename` to prevent directory traversal.
> 2. We will limit the audio file size to 10MB to prevent Denial of Service (DoS) through large uploads.
> 3. We will validate that uploaded audio files are valid audio formats (e.g., using `librosa` or magic bytes) before processing.
> 4. The Streamlit server will run on `localhost` (127.0.0.1) for testing.

## Summary of Technical Specifications

1. **Model Architecture Comparison**:
   - **BaselineCNN**: Custom 2D CNN (VGG-like)
   - **ResNet18d**: Pretrained `resnet18d` from `timm`
   - **EfficientNet-B0**: Pretrained `efficientnet_b0` from `timm`
2. **Data Augmentation**: SpecAugment (Time & Frequency masking) and additive Gaussian noise.
3. **Random Cropping & Sliding Window**:
   - **Training**: Randomly crop a 4-second segment from each audio file to improve generalization.
   - **Inference**: Use a sliding window approach with 50% overlap and average the predictions across the windows.
4. **Class Imbalance & Robustness**: Compute class weights and use `torch.nn.BCEWithLogitsLoss(pos_weight=...)` to handle any class distribution shifts.
5. **Scheduler**: `OneCycleLR` or `CosineAnnealingWarmRestarts` for learning rate scheduling.
6. **Reproducibility**: Set deterministic flags and seed all PRNGs (Python, NumPy, PyTorch, CUDA), including `torch.backends.cudnn.deterministic = True` and `torch.backends.cudnn.benchmark = False`.
7. **Threshold Optimization**: Find optimal decision threshold on the validation set by minimizing Equal Error Rate (EER) or maximizing F1, then apply it to the test set.
8. **Spectrogram Caching**: Precompute and cache Mel spectrograms to disk (or memory if appropriate) to prevent CPU feature-extraction bottlenecks during repeated epochs.
9. **Logging and Output Directory**: Track training progress via TensorBoard and save metrics to `outputs/metrics.csv`. Save checkpoints: `best_model.pt`, `last_model.pt`, `training_history.json`.

## Proposed Project Layout

```
project/
├── src/
│   ├── dataset.py            # Custom PyTorch Dataset with SpecAugment and caching
│   ├── model.py              # CNN, ResNet18d, and EfficientNet-B0 definitions
│   ├── train.py              # Core training/val loop, checkpointing, and metric logging
│   ├── predict_helper.py     # Sliding window inference helper
│   ├── utils.py              # EER/metric calculators, threshold optimizer, and plotters
│   ├── config.py             # Hyperparameter configs (FFT, Mel, LR, scheduler, epochs, batch)
│   └── tests/
│       └── test_pipeline.py  # Unit/integration tests for shapes and pipeline features
│
├── checkpoints/              # Directory for model checkpoints (.pt, history.json)
│   ├── best_model.pt
│   ├── last_model.pt
│   └── training_history.json
│
├── outputs/                  # Metrics CSVs and generated visual figures
│   ├── figures/
│   │   ├── roc.png
│   │   └── confusion_matrix.png
│   └── metrics.csv
│
├── predict.py                # Standalone CLI tool
├── app.py                    # Enhanced Streamlit web app
├── README.md                 # Project description, instructions, metrics, pipeline summary
├── requirements.txt          # Python library dependencies
└── deepfake_detection.ipynb  # Running Jupyter notebook version of pipeline
```

---

## Verification Plan

### Automated Tests
We will verify our code by running:
1. Python unit tests to check feature extraction, sliding window logic, and model shape compatibility.
   `conda run -n deepfake_audio python -m unittest discover -s src/tests/`

### Manual Verification
1. **Model Performance Targets:**
   - Overall Accuracy $\ge 80\%$
   - Equal Error Rate (EER) $\le 12\%$
   - F1-Score $\ge 80\%$
   - Per-Class Accuracy $\ge 75\%$
2. **Streamlit App Manual Testing:**
   - Launch Streamlit: `conda run -n deepfake_audio streamlit run app.py --server.port 8501 --server.address 127.0.0.1`
   - Upload sample audios via the browser subagent, verifying probability plots, spectrogram render, and latency display.
   - Record a 2-minute demonstration WebP video using the browser subagent.

### Security Verification
1. **Input Validation:** Test file uploads in Streamlit with files larger than 10MB to verify size restriction.
2. **Path Traversal:** Upload files with malicious path-traversal sequences in the filename (e.g., `../../test.wav`) to confirm the app renames files or sanitizes paths securely using `os.path.basename` and unique hashes.
3. **Format Validation:** Attempt to upload non-audio files (e.g., text or exe files renamed to `.wav`) to verify content validation (magic bytes or librosa exception handling).
