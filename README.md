# 🎭 Multimodal Emotion Recognition

**Human Behavior Modeling with Multimodal Data — Emotion Recognition from Video, Audio, and Text**

A production-ready deep learning pipeline that predicts emotional states from three input modalities:
- 🎥 **Video** → Facial expression analysis (MTCNN face detection + ResNet-50)
- 🔊 **Audio** → Speech prosody features (MFCCs, mel-spectrogram, chroma, ZCR, RMS)
- 📝 **Text** → Dialogue/spoken words (RoBERTa NLP encoder)

These are fused using **cross-modal attention** and classified into **7 emotion categories**: neutral, surprise, fear, sadness, joy, disgust, anger.

---

## 📁 Project Structure

```
emotion_recognition/
├── data/
│   ├── raw/              # Downloaded datasets (MELD, RAVDESS, FER2013)
│   ├── processed/        # Preprocessed features (.npy files)
│   │   ├── video/        # Face frame arrays
│   │   ├── audio/        # Audio feature arrays
│   │   └── text/         # Tokenized text (input_ids, attention_mask)
│   └── splits/           # Train/val/test split CSVs + class weights
├── model/
│   ├── __init__.py
│   ├── text_encoder.py       # RoBERTa-based text encoder
│   ├── audio_encoder.py      # CNN1D / wav2vec2 audio encoder
│   ├── video_encoder.py      # ResNet-50 + temporal aggregation
│   ├── fusion.py             # Cross-modal attention fusion
│   └── multimodal_emotion_model.py  # Full multimodal pipeline
├── checkpoints/          # Saved model weights
├── results/              # Evaluation outputs (plots, metrics)
├── logs/                 # TensorBoard logs
├── data_downloader.py    # Dataset download & verification
├── preprocess_video.py   # Video → face frames → .npy
├── preprocess_audio.py   # Audio → MFCC features → .npy
├── preprocess_text.py    # Text → RoBERTa tokens → .npy
├── build_dataset.py      # Align modalities + create splits
├── train.py              # Training loop with early stopping
├── evaluate.py           # Evaluation + ablation study
├── inference.py          # End-to-end video inference demo
├── config.yaml           # Central configuration
├── requirements.txt      # Python dependencies
└── README.md             # This file
```

---

## 🚀 Quick Start

### 1. Environment Setup

```bash
# Create virtual environment
python3 -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Verify GPU (optional but recommended)
python -c "import torch; print(f'CUDA: {torch.cuda.is_available()}, Device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"CPU\"}')"
```

### 2. Download Datasets

```bash
# Download all datasets (MELD, RAVDESS, FER2013)
python data_downloader.py

# Or download individually
python data_downloader.py --dataset meld
python data_downloader.py --dataset ravdess
python data_downloader.py --dataset fer2013
```

> **Note:** FER2013 requires the Kaggle API. Install with `pip install kaggle` and place your `kaggle.json` in `~/.kaggle/`.

### 3. Preprocess Data

```bash
# Process each modality
python preprocess_video.py    # Extract face frames
python preprocess_audio.py    # Extract audio features
python preprocess_text.py     # Tokenize transcripts

# Build aligned dataset with train/val/test splits
python build_dataset.py
```

### 4. Train the Model

```bash
# Train with default config
python train.py

# Train with custom hyperparameters
python train.py --epochs 30 --lr 2e-5 --batch_size 16

# Resume from checkpoint
python train.py --resume checkpoints/latest_model.pt

# Monitor training with TensorBoard
tensorboard --logdir logs/
```

### 5. Evaluate

```bash
# Full evaluation with ablation study
python evaluate.py

# Evaluate specific checkpoint
python evaluate.py --checkpoint checkpoints/best_model.pt

# Skip ablation study
python evaluate.py --no-ablation
```

### 6. Inference Demo

```bash
# Run inference on a video file
python inference.py --video path/to/your/video.mp4

# With specific checkpoint and device
python inference.py --video video.mp4 --checkpoint checkpoints/best_model.pt --device cuda
```

---

## 🏗️ Architecture

### Model Architecture

```
┌─────────────┐    ┌──────────────┐    ┌──────────────┐
│ Text Input  │    │ Audio Input  │    │ Video Input  │
│ (ids, mask) │    │ (MFCC feat)  │    │ (face frames)│
└──────┬──────┘    └──────┬───────┘    └──────┬───────┘
       │                  │                    │
┌──────▼──────┐    ┌──────▼───────┐    ┌──────▼───────┐
│   RoBERTa   │    │    CNN1D     │    │  ResNet-50   │
│  (frozen 8  │    │  3 conv      │    │  (frozen)    │
│   layers)   │    │  blocks      │    │  + mean pool │
│  768→256    │    │  134→256     │    │  2048→256    │
└──────┬──────┘    └──────┬───────┘    └──────┬───────┘
       │                  │                    │
  (B, 256)           (B, 256)             (B, 256)
       │                  │                    │
       └─────────┬────────┘────────────────────┘
                 │
        ┌────────▼────────┐
        │  Cross-Modal    │
        │  Attention      │
        │  (4 heads)      │
        └────────┬────────┘
                 │
            (B, 768)
                 │
        ┌────────▼────────┐
        │  Classifier     │
        │  768→256→7      │
        │  ReLU+Dropout   │
        └────────┬────────┘
                 │
            (B, 7) logits → softmax → emotion prediction
```

### Component Details

| Component | Architecture | Parameters | Output |
|-----------|-------------|------------|--------|
| **Text Encoder** | RoBERTa-base (8 layers frozen) | ~125M total, ~30M trainable | 256-dim |
| **Audio Encoder** | 3× CNN1D blocks + projection | ~1.2M | 256-dim |
| **Video Encoder** | ResNet-50 (frozen) + projection | ~23M total, ~4M trainable | 256-dim |
| **Fusion** | Cross-modal attention (4 heads) | ~800K | 768-dim |
| **Classifier** | 2-layer MLP with dropout | ~200K | 7-dim |

### Emotion Classes

| ID | Emotion | Description |
|----|---------|-------------|
| 0 | Neutral | No strong emotion |
| 1 | Surprise | Unexpected event reaction |
| 2 | Fear | Threat/danger response |
| 3 | Sadness | Loss/disappointment |
| 4 | Joy | Happiness/delight |
| 5 | Disgust | Revulsion/distaste |
| 6 | Anger | Frustration/hostility |

---

## 📊 Training Configuration

Key hyperparameters (see `config.yaml` for full details):

| Parameter | Value |
|-----------|-------|
| Optimizer | AdamW |
| Learning Rate | 2e-5 |
| LR Schedule | OneCycleLR (warmup + cosine) |
| Warmup Ratio | 10% |
| Batch Size | 16 |
| Max Epochs | 50 |
| Early Stopping | Patience=5 (on val weighted F1) |
| Gradient Clipping | max_norm=1.0 |
| Mixed Precision | Enabled (FP16) |
| Dropout | 0.3 |
| Weight Decay | 0.01 |

---

## 📈 Expected Results

### Multimodal vs. Unimodal Performance (MELD Dataset)

| Model | Accuracy | Weighted F1 | Macro F1 |
|-------|----------|-------------|----------|
| Text-only (RoBERTa) | ~58-62% | ~57-61% | ~35-40% |
| Audio-only (CNN1D) | ~30-35% | ~28-33% | ~18-22% |
| Video-only (ResNet-50) | ~28-32% | ~26-30% | ~15-20% |
| **Multimodal (Full)** | **~62-67%** | **~61-66%** | **~40-48%** |

> **Note:** Results vary based on data quality, preprocessing, and compute resources. MELD is a challenging benchmark due to class imbalance (neutral class dominates at ~47%).

### Per-Class Performance (Expected Ranges)

| Emotion | Precision | Recall | F1 |
|---------|-----------|--------|----|
| Neutral | 0.65-0.75 | 0.70-0.80 | 0.67-0.77 |
| Surprise | 0.50-0.60 | 0.45-0.55 | 0.47-0.57 |
| Fear | 0.15-0.30 | 0.10-0.25 | 0.12-0.27 |
| Sadness | 0.35-0.50 | 0.30-0.45 | 0.32-0.47 |
| Joy | 0.55-0.65 | 0.50-0.60 | 0.52-0.62 |
| Disgust | 0.10-0.25 | 0.08-0.20 | 0.09-0.22 |
| Anger | 0.40-0.55 | 0.35-0.50 | 0.37-0.52 |

---

## 📦 Datasets

### Primary: MELD (Multimodal EmotionLines Dataset)
- **Source:** Friends TV show dialogues
- **Size:** ~13,000 utterances
- **Modalities:** Video, Audio, Text
- **Labels:** 7 emotions
- **Website:** https://affective-meld.github.io/

### Secondary: RAVDESS
- **Source:** Professional actors
- **Size:** ~7,300 files
- **Modalities:** Audio, Video
- **Labels:** 8 emotions (mapped to 7)
- **Website:** https://zenodo.org/records/1188976

### Secondary: FER2013
- **Source:** Web-scraped faces
- **Size:** ~35,900 images
- **Modalities:** Image (face)
- **Labels:** 7 emotions
- **Source:** Kaggle

---

## 🛠️ Advanced Usage

### Custom Configuration

Edit `config.yaml` to customize:
```yaml
model:
  audio_encoder: "wav2vec2"    # Switch to wav2vec2
  video_encoder: "efficientnet" # Switch to EfficientNet-B0
  temporal_agg: "lstm"          # Use LSTM instead of mean pooling
  fusion_type: "mlp"            # Use MLP instead of attention
```

### TensorBoard Monitoring

```bash
tensorboard --logdir logs/ --port 6006
```

Tracks: loss, accuracy, weighted F1, per-class F1, learning rate.

### Inference on Custom Videos

```bash
# Requirements: ffmpeg installed for audio extraction
python inference.py --video my_video.mp4 --device cuda
```

The inference pipeline:
1. Extracts audio (ffmpeg/moviepy)
2. Detects faces (MTCNN)
3. Transcribes speech (OpenAI Whisper)
4. Runs multimodal prediction
5. Displays emotion probabilities

---

## 📄 License

This project is for academic and research purposes. Dataset licenses:
- MELD: [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)
- RAVDESS: [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)
- FER2013: Research use

---

## 📚 References

1. Poria, S., et al. (2019). "MELD: A Multimodal Multi-Party Dataset for Emotion Recognition in Conversations." *ACL 2019*.
2. Livingstone, S.R., & Russo, F.A. (2018). "The Ryerson Audio-Visual Database of Emotional Speech and Song (RAVDESS)." *PLoS ONE*.
3. Goodfellow, I.J., et al. (2013). "Challenges in Representation Learning: A report on three machine learning contests." *ICML 2013*.
4. Liu, Y., et al. (2019). "RoBERTa: A Robustly Optimized BERT Pretraining Approach." *arXiv:1907.11692*.
5. He, K., et al. (2016). "Deep Residual Learning for Image Recognition." *CVPR 2016*.
