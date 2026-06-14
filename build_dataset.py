"""
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
DATASET BUILDER — Multimodal Emotion Recognition Pipeline
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Aligns all three modalities (video, audio, text) by utterance ID and builds 
a PyTorch Dataset for training:
  1. Load preprocessed features from each modality
  2. Align by utterance ID
  3. Create train/val/test splits (70/15/15)
  4. Handle class imbalance with weighted sampling
  5. Build MultimodalEmotionDataset PyTorch Dataset class

Usage:
    python build_dataset.py
    python build_dataset.py --config config.yaml
"""

import os
import sys
import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from collections import Counter

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
import yaml
from tqdm import tqdm
from sklearn.model_selection import train_test_split


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# EMOTION LABEL MAPPING
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

EMOTION_TO_ID = {
    "neutral": 0,
    "surprise": 1,
    "fear": 2,
    "sadness": 3,
    "joy": 4,
    "disgust": 5,
    "anger": 6,
}

ID_TO_EMOTION = {v: k for k, v in EMOTION_TO_ID.items()}


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# MULTIMODAL EMOTION DATASET
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

class MultimodalEmotionDataset(Dataset):
    """
    PyTorch Dataset that aligns video, audio, and text features
    for multimodal emotion recognition.
    
    Each sample contains:
      - video_frames: (max_frames, 3, 224, 224) float32
      - audio_features: (134, T) float32
      - text_input_ids: (max_length,) int64
      - text_attention_mask: (max_length,) int64
      - label: int64 (0-6)
      - utterance_id: str
    
    Handles missing modalities gracefully by providing zero tensors.
    """

    def __init__(
        self,
        utterance_ids: List[str],
        labels: List[int],
        video_dir: str,
        audio_dir: str,
        text_dir: str,
        max_frames: int = 15,
        audio_feature_dim: int = 134,
        audio_time_steps: int = 94,
        text_max_length: int = 128,
        face_size: int = 224,
    ):
        """
        Args:
            utterance_ids: List of utterance identifiers
            labels: List of emotion labels (int)
            video_dir: Directory with video .npy files
            audio_dir: Directory with audio .npy files
            text_dir: Directory with text .npy files (input_ids, attention_mask)
            max_frames: Maximum video frames per utterance
            audio_feature_dim: Number of audio feature dimensions
            audio_time_steps: Number of audio time steps
            text_max_length: Maximum text token length
            face_size: Face image size (square)
        """
        self.utterance_ids = utterance_ids
        self.labels = labels
        self.video_dir = Path(video_dir)
        self.audio_dir = Path(audio_dir)
        self.text_dir = Path(text_dir)
        self.max_frames = max_frames
        self.audio_feature_dim = audio_feature_dim
        self.audio_time_steps = audio_time_steps
        self.text_max_length = text_max_length
        self.face_size = face_size

    def __len__(self) -> int:
        return len(self.utterance_ids)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        uid = self.utterance_ids[idx]
        label = self.labels[idx]

        # --- Load Video Features ---
        video_path = self.video_dir / f"{uid}.npy"
        if video_path.exists():
            video = np.load(video_path)
            # Ensure correct shape: (max_frames, 3, H, W)
            if video.shape[0] > self.max_frames:
                video = video[: self.max_frames]
            elif video.shape[0] < self.max_frames:
                pad = np.zeros(
                    (self.max_frames - video.shape[0], *video.shape[1:]),
                    dtype=np.float32,
                )
                video = np.concatenate([video, pad], axis=0)
            video = torch.tensor(video, dtype=torch.float32)
        else:
            video = torch.zeros(
                self.max_frames, 3, self.face_size, self.face_size,
                dtype=torch.float32,
            )

        # --- Load Audio Features ---
        audio_path = self.audio_dir / f"{uid}.npy"
        if audio_path.exists():
            audio = np.load(audio_path)
            # Ensure correct shape: (feature_dim, time_steps)
            if audio.ndim == 1:
                audio = audio.reshape(-1, 1)
            if audio.shape[1] > self.audio_time_steps:
                audio = audio[:, : self.audio_time_steps]
            elif audio.shape[1] < self.audio_time_steps:
                pad = np.zeros(
                    (audio.shape[0], self.audio_time_steps - audio.shape[1]),
                    dtype=np.float32,
                )
                audio = np.concatenate([audio, pad], axis=1)
            audio = torch.tensor(audio, dtype=torch.float32)
        else:
            audio = torch.zeros(
                self.audio_feature_dim, self.audio_time_steps,
                dtype=torch.float32,
            )

        # --- Load Text Features ---
        input_ids_path = self.text_dir / f"{uid}_input_ids.npy"
        attn_mask_path = self.text_dir / f"{uid}_attention_mask.npy"

        if input_ids_path.exists() and attn_mask_path.exists():
            input_ids = np.load(input_ids_path)
            attention_mask = np.load(attn_mask_path)
            input_ids = torch.tensor(input_ids, dtype=torch.long)
            attention_mask = torch.tensor(attention_mask, dtype=torch.long)
        else:
            input_ids = torch.zeros(self.text_max_length, dtype=torch.long)
            attention_mask = torch.zeros(self.text_max_length, dtype=torch.long)

        return {
            "video_frames": video,
            "audio_features": audio,
            "text_input_ids": input_ids,
            "text_attention_mask": attention_mask,
            "label": torch.tensor(label, dtype=torch.long),
            "utterance_id": uid,
        }


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# CLASS WEIGHT CALCULATOR
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def compute_class_weights(labels: List[int], num_classes: int = 7) -> torch.Tensor:
    """
    Compute inverse frequency class weights for handling imbalance.
    
    Formula: weight_c = N / (num_classes * count_c)
    
    Args:
        labels: List of integer class labels
        num_classes: Total number of classes
        
    Returns:
        Tensor of class weights (num_classes,)
    """
    counts = Counter(labels)
    total = len(labels)
    weights = []

    for c in range(num_classes):
        count = counts.get(c, 1)  # avoid division by zero
        w = total / (num_classes * count)
        weights.append(w)

    weights = torch.tensor(weights, dtype=torch.float32)
    # Normalize so mean weight = 1.0
    weights = weights / weights.mean()

    return weights


def create_weighted_sampler(labels: List[int]) -> WeightedRandomSampler:
    """
    Create a WeightedRandomSampler for class-balanced training.
    
    Each sample gets a sampling weight inversely proportional to 
    its class frequency, ensuring rare emotions are seen more often.
    
    Args:
        labels: List of integer class labels
        
    Returns:
        WeightedRandomSampler instance
    """
    counts = Counter(labels)
    total = len(labels)

    # Per-sample weight = 1 / class_count
    sample_weights = [1.0 / counts[label] for label in labels]
    sample_weights = torch.tensor(sample_weights, dtype=torch.float64)

    return WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(sample_weights),
        replacement=True,
    )


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# SPLIT BUILDER
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def build_splits(
    metadata_path: str,
    output_dir: str,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Create train/val/test splits from metadata CSV.
    
    If MELD already has predefined splits (train/dev/test), we use those.
    Otherwise, we perform stratified splitting to maintain emotion distribution.
    
    Args:
        metadata_path: Path to metadata.csv from text preprocessing
        output_dir: Directory to save split CSVs
        train_ratio: Fraction for training
        val_ratio: Fraction for validation
        test_ratio: Fraction for testing
        seed: Random seed for reproducibility
        
    Returns:
        Tuple of (train_df, val_df, test_df)
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    metadata = pd.read_csv(metadata_path)

    # Check if MELD splits are already defined
    if "split" in metadata.columns:
        # Use MELD's predefined splits
        split_map = {"train": "train", "dev": "val", "test": "test"}
        metadata["split_clean"] = metadata["split"].map(
            lambda x: split_map.get(x, x)
        )

        train_df = metadata[metadata["split_clean"] == "train"].copy()
        val_df = metadata[metadata["split_clean"] == "val"].copy()
        test_df = metadata[metadata["split_clean"] == "test"].copy()

        # If any split is empty, fall back to random splitting
        if len(train_df) == 0 or len(val_df) == 0 or len(test_df) == 0:
            print("  ⚠ Predefined splits incomplete, using stratified splitting...")
            train_df, val_df, test_df = _stratified_split(
                metadata, train_ratio, val_ratio, test_ratio, seed
            )
        else:
            print("  ✓ Using MELD predefined splits")
    else:
        train_df, val_df, test_df = _stratified_split(
            metadata, train_ratio, val_ratio, test_ratio, seed
        )

    # Map emotion strings to integer labels
    for df in [train_df, val_df, test_df]:
        df["label"] = df["emotion"].map(EMOTION_TO_ID)
        # Handle unmapped emotions
        df["label"] = df["label"].fillna(0).astype(int)

    # Save splits
    train_df.to_csv(output_path / "train.csv", index=False)
    val_df.to_csv(output_path / "val.csv", index=False)
    test_df.to_csv(output_path / "test.csv", index=False)

    # Save label mapping
    label_map = {"emotion_to_id": EMOTION_TO_ID, "id_to_emotion": ID_TO_EMOTION}
    with open(output_path / "label_map.json", "w") as f:
        json.dump(label_map, f, indent=2)

    return train_df, val_df, test_df


def _stratified_split(
    df: pd.DataFrame,
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    seed: int,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Perform stratified train/val/test splitting."""
    print("  → Performing stratified splitting...")

    # First split: train vs. (val + test)
    train_df, temp_df = train_test_split(
        df,
        train_size=train_ratio,
        stratify=df["emotion"],
        random_state=seed,
    )

    # Second split: val vs. test
    val_relative = val_ratio / (val_ratio + test_ratio)
    val_df, test_df = train_test_split(
        temp_df,
        train_size=val_relative,
        stratify=temp_df["emotion"],
        random_state=seed,
    )

    return train_df, val_df, test_df


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# DATALOADER BUILDER
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def create_dataloaders(
    splits_dir: str,
    video_dir: str,
    audio_dir: str,
    text_dir: str,
    batch_size: int = 16,
    num_workers: int = 4,
    max_frames: int = 15,
    text_max_length: int = 128,
    use_weighted_sampling: bool = True,
) -> Tuple[DataLoader, DataLoader, DataLoader, torch.Tensor]:
    """
    Create DataLoaders for train/val/test splits.
    
    Args:
        splits_dir: Directory containing train.csv, val.csv, test.csv
        video_dir: Directory with processed video features
        audio_dir: Directory with processed audio features
        text_dir: Directory with processed text features
        batch_size: Batch size
        num_workers: Number of data loading workers
        max_frames: Max video frames
        text_max_length: Max text token length
        use_weighted_sampling: Whether to use weighted sampling for training
        
    Returns:
        Tuple of (train_loader, val_loader, test_loader, class_weights)
    """
    splits_path = Path(splits_dir)

    loaders = {}
    class_weights = None

    for split in ["train", "val", "test"]:
        csv_path = splits_path / f"{split}.csv"
        if not csv_path.exists():
            raise FileNotFoundError(f"Split CSV not found: {csv_path}")

        df = pd.read_csv(csv_path)
        utterance_ids = df["utterance_id"].tolist()
        labels = df["label"].tolist()

        dataset = MultimodalEmotionDataset(
            utterance_ids=utterance_ids,
            labels=labels,
            video_dir=video_dir,
            audio_dir=audio_dir,
            text_dir=text_dir,
            max_frames=max_frames,
            text_max_length=text_max_length,
        )

        if split == "train":
            # Compute class weights for loss function
            class_weights = compute_class_weights(labels, num_classes=7)

            # Weighted sampler for balanced training
            if use_weighted_sampling:
                sampler = create_weighted_sampler(labels)
                loader = DataLoader(
                    dataset,
                    batch_size=batch_size,
                    sampler=sampler,
                    num_workers=num_workers,
                    pin_memory=True,
                    drop_last=True,
                )
            else:
                loader = DataLoader(
                    dataset,
                    batch_size=batch_size,
                    shuffle=True,
                    num_workers=num_workers,
                    pin_memory=True,
                    drop_last=True,
                )
        else:
            loader = DataLoader(
                dataset,
                batch_size=batch_size,
                shuffle=False,
                num_workers=num_workers,
                pin_memory=True,
            )

        loaders[split] = loader

    return loaders["train"], loaders["val"], loaders["test"], class_weights


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# MAIN BUILD PIPELINE
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def main():
    parser = argparse.ArgumentParser(
        description="Build Multimodal Emotion Dataset"
    )
    parser.add_argument("--config", type=str, default="config.yaml")
    args = parser.parse_args()

    # Load config
    base_dir = Path(__file__).parent
    config_path = Path(args.config)
    if config_path.exists():
        with open(config_path) as f:
            config = yaml.safe_load(f)
    else:
        config = {}

    # Paths
    video_dir = str(base_dir / "data" / "processed" / "video")
    audio_dir = str(base_dir / "data" / "processed" / "audio")
    text_dir = str(base_dir / "data" / "processed" / "text")
    splits_dir = str(base_dir / "data" / "splits")

    print("━" * 60)
    print("  Dataset Builder — Multimodal Emotion Recognition")
    print("━" * 60)

    # Step 1: Find metadata
    metadata_path = Path(text_dir) / "metadata.csv"
    if not metadata_path.exists():
        print(f"  ✗ metadata.csv not found at {metadata_path}")
        print("  → Run preprocess_text.py first!")
        sys.exit(1)

    # Step 2: Build splits
    print("\n[1/3] Building train/val/test splits...")
    dataset_config = config.get("dataset", {})
    train_df, val_df, test_df = build_splits(
        str(metadata_path),
        splits_dir,
        train_ratio=dataset_config.get("train_ratio", 0.70),
        val_ratio=dataset_config.get("val_ratio", 0.15),
        test_ratio=dataset_config.get("test_ratio", 0.15),
        seed=config.get("training", {}).get("seed", 42),
    )

    # Step 3: Print statistics
    print("\n[2/3] Dataset Statistics:")
    print(f"\n  ┌─── Split Sizes ───┐")
    print(f"  │  Train: {len(train_df):>6d}")
    print(f"  │  Val:   {len(val_df):>6d}")
    print(f"  │  Test:  {len(test_df):>6d}")
    print(f"  │  Total: {len(train_df) + len(val_df) + len(test_df):>6d}")
    print(f"  └─────────────────────┘")

    # Class distribution per split
    for split_name, df in [("Train", train_df), ("Val", val_df), ("Test", test_df)]:
        print(f"\n  {split_name} class distribution:")
        for emotion, count in df["emotion"].value_counts().items():
            pct = count / len(df) * 100
            print(f"    {emotion:<12s} {count:>5d} ({pct:5.1f}%)")

    # Step 4: Compute class weights
    print("\n[3/3] Computing class weights for imbalanced learning...")
    class_weights = compute_class_weights(train_df["label"].tolist(), num_classes=7)
    print(f"\n  Class weights:")
    for emotion_id, weight in enumerate(class_weights):
        emotion_name = ID_TO_EMOTION[emotion_id]
        print(f"    {emotion_name:<12s} {weight:.4f}")

    # Save class weights
    weights_path = Path(splits_dir) / "class_weights.npy"
    np.save(weights_path, class_weights.numpy())
    print(f"\n  ✓ Saved class weights to {weights_path}")

    # Step 5: Verify data availability
    print("\n  ┌─── Modality Availability ───┐")
    for modality, mod_dir in [("Video", video_dir), ("Audio", audio_dir), ("Text", text_dir)]:
        mod_path = Path(mod_dir)
        if mod_path.exists():
            npy_files = list(mod_path.glob("*.npy"))
            print(f"  │  {modality:<8s} ✓ {len(npy_files):>5d} files")
        else:
            print(f"  │  {modality:<8s} ✗ Directory not found")
    print(f"  └──────────────────────────────┘")

    # Step 6: Test DataLoader
    print("\n  Testing DataLoader...")
    try:
        train_loader, val_loader, test_loader, cw = create_dataloaders(
            splits_dir=splits_dir,
            video_dir=video_dir,
            audio_dir=audio_dir,
            text_dir=text_dir,
            batch_size=4,
            num_workers=0,  # Use 0 for testing
        )

        batch = next(iter(train_loader))
        print(f"  ✓ DataLoader working!")
        print(f"    Batch keys: {list(batch.keys())}")
        print(f"    Video shape:  {batch['video_frames'].shape}")
        print(f"    Audio shape:  {batch['audio_features'].shape}")
        print(f"    Text IDs:     {batch['text_input_ids'].shape}")
        print(f"    Labels:       {batch['label']}")
    except Exception as e:
        print(f"  ⚠ DataLoader test failed: {e}")
        print("  → This is expected if preprocessed data is not available yet.")

    print("\n" + "━" * 60)
    print("  ✓ Dataset build complete!")
    print("━" * 60)


if __name__ == "__main__":
    main()
