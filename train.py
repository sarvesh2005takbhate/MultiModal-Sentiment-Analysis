"""
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
TRAINING PIPELINE — Multimodal Emotion Recognition
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Complete training loop for the multimodal emotion recognition model.

Features:
  • AdamW optimizer with linear warmup + cosine decay
  • CrossEntropyLoss with class weights for imbalance
  • Mixed precision training (torch.cuda.amp)
  • Gradient clipping (max_norm=1.0)
  • Early stopping on validation weighted F1 (patience=5)
  • Best model checkpointing
  • TensorBoard logging
  • Per-epoch metrics: loss, accuracy, weighted F1, per-class F1

Usage:
    python train.py
    python train.py --config config.yaml
    python train.py --epochs 30 --lr 2e-5 --batch_size 16
"""

import os
import sys
import time
import argparse
import json
from pathlib import Path
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import OneCycleLR
from torch.utils.tensorboard import SummaryWriter
import yaml
from tqdm import tqdm
from sklearn.metrics import (
    f1_score,
    accuracy_score,
    classification_report,
)

# Local imports
from model.multimodal_emotion_model import MultimodalEmotionModel, build_model_from_config
from build_dataset import (
    create_dataloaders,
    ID_TO_EMOTION,
    EMOTION_TO_ID,
)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# TRAINING ENGINE
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

class Trainer:
    """
    Training engine for the multimodal emotion recognition model.
    
    Handles:
      - Training loop with mixed precision
      - Validation with early stopping
      - Checkpointing (best model on val F1)
      - TensorBoard logging
      - Learning rate scheduling (warmup + cosine decay)
    """

    def __init__(
        self,
        model: nn.Module,
        train_loader,
        val_loader,
        config: dict,
        device: torch.device,
        checkpoint_dir: str = "checkpoints",
        log_dir: str = "logs",
    ):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config
        self.device = device
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

        # Training config
        train_cfg = config.get("training", {})
        self.epochs = train_cfg.get("epochs", 50)
        self.lr = train_cfg.get("learning_rate", 2e-5)
        self.weight_decay = train_cfg.get("weight_decay", 0.01)
        self.max_grad_norm = train_cfg.get("max_grad_norm", 1.0)
        self.patience = train_cfg.get("patience", 5)
        self.warmup_ratio = train_cfg.get("warmup_ratio", 0.1)
        self.use_amp = train_cfg.get("mixed_precision", True)
        self.log_interval = train_cfg.get("log_interval", 10)

        # Loss function with class weights
        class_weights_path = Path("data/splits/class_weights.npy")
        if class_weights_path.exists():
            class_weights = torch.tensor(
                np.load(class_weights_path), dtype=torch.float32
            ).to(device)
            print(f"  ✓ Loaded class weights: {class_weights.cpu().tolist()}")
        else:
            class_weights = None
            print("  ⚠ No class weights found, using uniform weights")

        self.criterion = nn.CrossEntropyLoss(weight=class_weights)

        # Optimizer: AdamW with weight decay
        self.optimizer = AdamW(
            self.model.parameters(),
            lr=self.lr,
            weight_decay=self.weight_decay,
            betas=(0.9, 0.999),
            eps=1e-8,
        )

        # Learning rate scheduler: OneCycleLR (warmup + cosine annealing)
        total_steps = len(train_loader) * self.epochs
        self.scheduler = OneCycleLR(
            self.optimizer,
            max_lr=self.lr,
            total_steps=total_steps,
            pct_start=self.warmup_ratio,
            anneal_strategy="cos",
            div_factor=25.0,
            final_div_factor=1000.0,
        )

        # Mixed precision
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp and device.type == "cuda")

        # TensorBoard
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.writer = SummaryWriter(log_dir=str(Path(log_dir) / timestamp))

        # Early stopping state
        self.best_val_f1 = 0.0
        self.patience_counter = 0
        self.best_epoch = 0

        # Training history
        self.history = {
            "train_loss": [],
            "train_acc": [],
            "train_f1": [],
            "val_loss": [],
            "val_acc": [],
            "val_f1": [],
            "learning_rates": [],
        }

    def train_epoch(self, epoch: int) -> dict:
        """Run one training epoch."""
        self.model.train()

        total_loss = 0.0
        all_preds = []
        all_labels = []
        num_batches = 0

        pbar = tqdm(
            self.train_loader,
            desc=f"  Epoch {epoch + 1}/{self.epochs} [Train]",
            ncols=100,
        )

        for batch_idx, batch in enumerate(pbar):
            # Move batch to device
            text_ids = batch["text_input_ids"].to(self.device)
            text_mask = batch["text_attention_mask"].to(self.device)
            audio = batch["audio_features"].to(self.device)
            video = batch["video_frames"].to(self.device)
            labels = batch["label"].to(self.device)

            # Forward pass with mixed precision
            with torch.amp.autocast("cuda", enabled=self.use_amp and self.device.type == "cuda"):
                logits = self.model(text_ids, text_mask, audio, video)
                loss = self.criterion(logits, labels)

            # Backward pass
            self.optimizer.zero_grad()
            self.scaler.scale(loss).backward()

            # Gradient clipping
            self.scaler.unscale_(self.optimizer)
            nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)

            self.scaler.step(self.optimizer)
            self.scaler.update()
            self.scheduler.step()

            # Track metrics
            total_loss += loss.item()
            preds = logits.argmax(dim=-1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels.cpu().numpy())
            num_batches += 1

            # Update progress bar
            if (batch_idx + 1) % self.log_interval == 0:
                avg_loss = total_loss / num_batches
                pbar.set_postfix(
                    loss=f"{avg_loss:.4f}",
                    lr=f"{self.scheduler.get_last_lr()[0]:.2e}",
                )

        # Compute epoch metrics
        avg_loss = total_loss / num_batches
        accuracy = accuracy_score(all_labels, all_preds)
        weighted_f1 = f1_score(all_labels, all_preds, average="weighted", zero_division=0)
        per_class_f1 = f1_score(all_labels, all_preds, average=None, zero_division=0)

        return {
            "loss": avg_loss,
            "accuracy": accuracy,
            "weighted_f1": weighted_f1,
            "per_class_f1": per_class_f1,
        }

    @torch.no_grad()
    def validate(self, epoch: int) -> dict:
        """Run validation."""
        self.model.eval()

        total_loss = 0.0
        all_preds = []
        all_labels = []
        num_batches = 0

        pbar = tqdm(
            self.val_loader,
            desc=f"  Epoch {epoch + 1}/{self.epochs} [Val]  ",
            ncols=100,
        )

        for batch in pbar:
            text_ids = batch["text_input_ids"].to(self.device)
            text_mask = batch["text_attention_mask"].to(self.device)
            audio = batch["audio_features"].to(self.device)
            video = batch["video_frames"].to(self.device)
            labels = batch["label"].to(self.device)

            with torch.amp.autocast("cuda", enabled=self.use_amp and self.device.type == "cuda"):
                logits = self.model(text_ids, text_mask, audio, video)
                loss = self.criterion(logits, labels)

            total_loss += loss.item()
            preds = logits.argmax(dim=-1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels.cpu().numpy())
            num_batches += 1

        avg_loss = total_loss / max(num_batches, 1)
        accuracy = accuracy_score(all_labels, all_preds)
        weighted_f1 = f1_score(all_labels, all_preds, average="weighted", zero_division=0)
        per_class_f1 = f1_score(all_labels, all_preds, average=None, zero_division=0)

        return {
            "loss": avg_loss,
            "accuracy": accuracy,
            "weighted_f1": weighted_f1,
            "per_class_f1": per_class_f1,
        }

    def save_checkpoint(self, epoch: int, metrics: dict, is_best: bool = False):
        """Save model checkpoint."""
        checkpoint = {
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "scaler_state_dict": self.scaler.state_dict(),
            "metrics": metrics,
            "config": self.config,
        }

        # Save latest checkpoint
        latest_path = self.checkpoint_dir / "latest_model.pt"
        torch.save(checkpoint, latest_path)

        # Save best checkpoint
        if is_best:
            best_path = self.checkpoint_dir / "best_model.pt"
            torch.save(checkpoint, best_path)
            print(f"  ★ New best model saved! Val F1: {metrics['val_f1']:.4f}")

    def train(self):
        """Complete training loop with early stopping."""
        print("\n" + "━" * 60)
        print("  Starting Training")
        print("━" * 60)

        model_summary = self.model.get_model_summary()
        print(f"  Total parameters:     {model_summary['total_params']:,}")
        print(f"  Trainable parameters: {model_summary['trainable_params']:,}")
        print(f"  Epochs: {self.epochs}, LR: {self.lr}, Patience: {self.patience}")
        print(f"  Device: {self.device}")
        print(f"  Mixed precision: {self.use_amp}")
        print()

        start_time = time.time()

        for epoch in range(self.epochs):
            epoch_start = time.time()

            # Train
            train_metrics = self.train_epoch(epoch)

            # Validate
            val_metrics = self.validate(epoch)

            epoch_time = time.time() - epoch_start

            # Log metrics
            current_lr = self.scheduler.get_last_lr()[0]
            self.history["train_loss"].append(train_metrics["loss"])
            self.history["train_acc"].append(train_metrics["accuracy"])
            self.history["train_f1"].append(train_metrics["weighted_f1"])
            self.history["val_loss"].append(val_metrics["loss"])
            self.history["val_acc"].append(val_metrics["accuracy"])
            self.history["val_f1"].append(val_metrics["weighted_f1"])
            self.history["learning_rates"].append(current_lr)

            # TensorBoard logging
            self.writer.add_scalar("Loss/train", train_metrics["loss"], epoch)
            self.writer.add_scalar("Loss/val", val_metrics["loss"], epoch)
            self.writer.add_scalar("Accuracy/train", train_metrics["accuracy"], epoch)
            self.writer.add_scalar("Accuracy/val", val_metrics["accuracy"], epoch)
            self.writer.add_scalar("F1_weighted/train", train_metrics["weighted_f1"], epoch)
            self.writer.add_scalar("F1_weighted/val", val_metrics["weighted_f1"], epoch)
            self.writer.add_scalar("LearningRate", current_lr, epoch)

            # Per-class F1 logging
            for cls_id, f1_val in enumerate(val_metrics["per_class_f1"]):
                emotion = ID_TO_EMOTION.get(cls_id, f"class_{cls_id}")
                self.writer.add_scalar(f"F1_per_class/{emotion}", f1_val, epoch)

            # Print epoch summary
            print(f"\n  ┌─── Epoch {epoch + 1}/{self.epochs} ({epoch_time:.1f}s) ───┐")
            print(f"  │  Train — Loss: {train_metrics['loss']:.4f}, "
                  f"Acc: {train_metrics['accuracy']:.4f}, "
                  f"F1: {train_metrics['weighted_f1']:.4f}")
            print(f"  │  Val   — Loss: {val_metrics['loss']:.4f}, "
                  f"Acc: {val_metrics['accuracy']:.4f}, "
                  f"F1: {val_metrics['weighted_f1']:.4f}")
            print(f"  │  LR: {current_lr:.2e}")

            # Per-class F1
            print(f"  │  Per-class F1 (val):")
            for cls_id in range(len(val_metrics["per_class_f1"])):
                emotion = ID_TO_EMOTION.get(cls_id, f"class_{cls_id}")
                f1_val = val_metrics["per_class_f1"][cls_id]
                print(f"  │    {emotion:<12s} {f1_val:.4f}")

            # Early stopping check
            is_best = val_metrics["weighted_f1"] > self.best_val_f1
            if is_best:
                self.best_val_f1 = val_metrics["weighted_f1"]
                self.best_epoch = epoch
                self.patience_counter = 0
            else:
                self.patience_counter += 1

            print(f"  │  Best F1: {self.best_val_f1:.4f} (epoch {self.best_epoch + 1})")
            print(f"  │  Patience: {self.patience_counter}/{self.patience}")
            print(f"  └──────────────────────────────────────┘")

            # Save checkpoint
            combined_metrics = {
                "train_loss": train_metrics["loss"],
                "train_acc": train_metrics["accuracy"],
                "train_f1": train_metrics["weighted_f1"],
                "val_loss": val_metrics["loss"],
                "val_acc": val_metrics["accuracy"],
                "val_f1": val_metrics["weighted_f1"],
            }
            self.save_checkpoint(epoch, combined_metrics, is_best=is_best)

            # Early stopping
            if self.patience_counter >= self.patience:
                print(f"\n  ⚠ Early stopping triggered at epoch {epoch + 1}")
                break

        total_time = time.time() - start_time
        print(f"\n  ✓ Training complete in {total_time / 60:.1f} minutes")
        print(f"  ★ Best validation F1: {self.best_val_f1:.4f} (epoch {self.best_epoch + 1})")

        # Save training history
        history_path = self.checkpoint_dir / "training_history.json"
        with open(history_path, "w") as f:
            json.dump(self.history, f, indent=2)

        self.writer.close()

        return self.history


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# ENTRY POINT
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def main():
    parser = argparse.ArgumentParser(description="Train Multimodal Emotion Model")
    parser.add_argument("--config", type=str, default="config.yaml")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--resume", type=str, default=None,
                       help="Path to checkpoint to resume from")
    args = parser.parse_args()

    # Load configuration
    config_path = Path(args.config)
    if config_path.exists():
        with open(config_path) as f:
            config = yaml.safe_load(f)
    else:
        config = {}

    # Override config with CLI arguments
    train_cfg = config.setdefault("training", {})
    if args.epochs is not None:
        train_cfg["epochs"] = args.epochs
    if args.lr is not None:
        train_cfg["learning_rate"] = args.lr
    if args.batch_size is not None:
        train_cfg["batch_size"] = args.batch_size

    # Device selection
    if args.device:
        device = torch.device(args.device)
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    # Set random seed
    seed = train_cfg.get("seed", 42)
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    print("━" * 60)
    print("  Multimodal Emotion Recognition — Training")
    print("━" * 60)
    print(f"  Device: {device}")
    print(f"  Config: {args.config}")

    # Build data loaders
    base_dir = Path(__file__).parent
    batch_size = train_cfg.get("batch_size", 16)
    num_workers = train_cfg.get("num_workers", 4)

    print(f"\n  Loading datasets (batch_size={batch_size})...")
    try:
        train_loader, val_loader, test_loader, class_weights = create_dataloaders(
            splits_dir=str(base_dir / "data" / "splits"),
            video_dir=str(base_dir / "data" / "processed" / "video"),
            audio_dir=str(base_dir / "data" / "processed" / "audio"),
            text_dir=str(base_dir / "data" / "processed" / "text"),
            batch_size=batch_size,
            num_workers=num_workers,
        )
        print(f"  ✓ Train: {len(train_loader)} batches")
        print(f"  ✓ Val:   {len(val_loader)} batches")
        print(f"  ✓ Test:  {len(test_loader)} batches")
    except FileNotFoundError as e:
        print(f"\n  ✗ Data not found: {e}")
        print("  → Run these preprocessing steps first:")
        print("    1. python data_downloader.py")
        print("    2. python preprocess_video.py")
        print("    3. python preprocess_audio.py")
        print("    4. python preprocess_text.py")
        print("    5. python build_dataset.py")
        sys.exit(1)

    # Build model
    print(f"\n  Building model...")
    model = build_model_from_config(config)

    # Resume from checkpoint if specified
    if args.resume:
        print(f"  Loading checkpoint: {args.resume}")
        checkpoint = torch.load(args.resume, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
        print(f"  ✓ Resumed from epoch {checkpoint['epoch'] + 1}")

    # Initialize trainer
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        config=config,
        device=device,
        checkpoint_dir=str(base_dir / "checkpoints"),
        log_dir=str(base_dir / "logs"),
    )

    # Run training
    history = trainer.train()

    print("\n  Training pipeline complete!")
    print("  Next step: python evaluate.py")


if __name__ == "__main__":
    main()
