"""
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
EVALUATION SCRIPT — Multimodal Emotion Recognition
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Comprehensive evaluation of the trained multimodal emotion model:
  1. Load best checkpoint
  2. Run inference on test set
  3. Print: accuracy, weighted F1, macro F1, per-class precision/recall/F1
  4. Plot: confusion matrix (seaborn heatmap), ROC curves (one-vs-rest)
  5. Ablation study: unimodal baselines (text-only, audio-only, video-only)
  6. Compare all baselines vs full multimodal model in a results table

Usage:
    python evaluate.py
    python evaluate.py --checkpoint checkpoints/best_model.pt
    python evaluate.py --no-ablation       # skip unimodal baselines
"""

import os
import sys
import argparse
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for saving plots
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    classification_report,
    confusion_matrix,
    roc_curve,
    auc,
)
from sklearn.preprocessing import label_binarize

# Local imports
from model.multimodal_emotion_model import MultimodalEmotionModel, build_model_from_config
from build_dataset import (
    create_dataloaders,
    ID_TO_EMOTION,
    EMOTION_TO_ID,
)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# EVALUATION ENGINE
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

class Evaluator:
    """
    Evaluation engine for the multimodal emotion recognition model.
    
    Supports:
      - Full multimodal evaluation
      - Unimodal ablation studies
      - Confusion matrix visualization
      - ROC curve plotting
      - Results summary table
    """

    def __init__(
        self,
        model: nn.Module,
        test_loader,
        device: torch.device,
        output_dir: str = "results",
    ):
        self.model = model.to(device)
        self.test_loader = test_loader
        self.device = device
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.num_classes = 7
        self.emotion_names = [ID_TO_EMOTION[i] for i in range(self.num_classes)]

    @torch.no_grad()
    def run_inference(
        self,
        mode: str = "multimodal",
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Run inference on the test set.
        
        Args:
            mode: "multimodal", "text_only", "audio_only", or "video_only"
            
        Returns:
            Tuple of (all_labels, all_preds, all_probs)
        """
        self.model.eval()

        all_labels = []
        all_preds = []
        all_probs = []

        desc = f"  Evaluating [{mode}]"
        for batch in tqdm(self.test_loader, desc=desc, ncols=90):
            text_ids = batch["text_input_ids"].to(self.device)
            text_mask = batch["text_attention_mask"].to(self.device)
            audio = batch["audio_features"].to(self.device)
            video = batch["video_frames"].to(self.device)
            labels = batch["label"].to(self.device)

            # Modality ablation: zero out unused modalities
            if mode == "text_only":
                audio = None
                video = None
            elif mode == "audio_only":
                text_ids = None
                text_mask = None
                video = None
            elif mode == "video_only":
                text_ids = None
                text_mask = None
                audio = None

            logits = self.model(text_ids, text_mask, audio, video)
            probs = torch.softmax(logits, dim=-1)
            preds = logits.argmax(dim=-1)

            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(preds.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())

        return (
            np.array(all_labels),
            np.array(all_preds),
            np.array(all_probs),
        )

    def compute_metrics(
        self,
        labels: np.ndarray,
        preds: np.ndarray,
        mode: str = "multimodal",
    ) -> Dict:
        """Compute comprehensive evaluation metrics."""
        metrics = {
            "mode": mode,
            "accuracy": accuracy_score(labels, preds),
            "weighted_f1": f1_score(labels, preds, average="weighted", zero_division=0),
            "macro_f1": f1_score(labels, preds, average="macro", zero_division=0),
            "weighted_precision": precision_score(labels, preds, average="weighted", zero_division=0),
            "weighted_recall": recall_score(labels, preds, average="weighted", zero_division=0),
        }

        # Per-class metrics
        per_class_f1 = f1_score(labels, preds, average=None, zero_division=0)
        per_class_precision = precision_score(labels, preds, average=None, zero_division=0)
        per_class_recall = recall_score(labels, preds, average=None, zero_division=0)

        for i in range(min(len(per_class_f1), self.num_classes)):
            emotion = self.emotion_names[i]
            metrics[f"{emotion}_f1"] = per_class_f1[i]
            metrics[f"{emotion}_precision"] = per_class_precision[i]
            metrics[f"{emotion}_recall"] = per_class_recall[i]

        return metrics

    def print_metrics(self, labels: np.ndarray, preds: np.ndarray, mode: str = "multimodal"):
        """Print formatted evaluation metrics."""
        metrics = self.compute_metrics(labels, preds, mode)

        print(f"\n  ┌─── {mode.upper()} Evaluation Results ───┐")
        print(f"  │  Accuracy:          {metrics['accuracy']:.4f}")
        print(f"  │  Weighted F1:       {metrics['weighted_f1']:.4f}")
        print(f"  │  Macro F1:          {metrics['macro_f1']:.4f}")
        print(f"  │  Weighted Precision: {metrics['weighted_precision']:.4f}")
        print(f"  │  Weighted Recall:    {metrics['weighted_recall']:.4f}")
        print(f"  │")
        print(f"  │  Per-class metrics:")
        print(f"  │  {'Emotion':<12s} {'Prec':>6s} {'Rec':>6s} {'F1':>6s}")
        print(f"  │  {'─' * 32}")

        for emotion in self.emotion_names:
            p = metrics.get(f"{emotion}_precision", 0)
            r = metrics.get(f"{emotion}_recall", 0)
            f = metrics.get(f"{emotion}_f1", 0)
            print(f"  │  {emotion:<12s} {p:6.4f} {r:6.4f} {f:6.4f}")

        print(f"  └─{'─' * 40}─┘")

        # Full sklearn classification report
        print(f"\n  Detailed Classification Report ({mode}):")
        print(classification_report(
            labels, preds,
            target_names=self.emotion_names[:len(set(labels))],
            zero_division=0,
        ))

        return metrics

    def plot_confusion_matrix(
        self,
        labels: np.ndarray,
        preds: np.ndarray,
        mode: str = "multimodal",
    ):
        """Plot and save confusion matrix as a seaborn heatmap."""
        cm = confusion_matrix(labels, preds)

        # Normalize by row (true labels)
        cm_normalized = cm.astype("float") / cm.sum(axis=1, keepdims=True)
        cm_normalized = np.nan_to_num(cm_normalized)

        fig, axes = plt.subplots(1, 2, figsize=(18, 7))

        # Raw counts
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=self.emotion_names,
            yticklabels=self.emotion_names,
            ax=axes[0],
        )
        axes[0].set_title(f"Confusion Matrix (Counts) — {mode}", fontsize=13, fontweight="bold")
        axes[0].set_xlabel("Predicted", fontsize=11)
        axes[0].set_ylabel("True", fontsize=11)

        # Normalized
        sns.heatmap(
            cm_normalized,
            annot=True,
            fmt=".2f",
            cmap="YlOrRd",
            xticklabels=self.emotion_names,
            yticklabels=self.emotion_names,
            ax=axes[1],
        )
        axes[1].set_title(f"Confusion Matrix (Normalized) — {mode}", fontsize=13, fontweight="bold")
        axes[1].set_xlabel("Predicted", fontsize=11)
        axes[1].set_ylabel("True", fontsize=11)

        plt.tight_layout()
        save_path = self.output_dir / f"confusion_matrix_{mode}.png"
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"  ✓ Confusion matrix saved: {save_path}")

    def plot_roc_curves(
        self,
        labels: np.ndarray,
        probs: np.ndarray,
        mode: str = "multimodal",
    ):
        """Plot one-vs-rest ROC curves for all emotion classes."""
        # Binarize labels for one-vs-rest
        labels_bin = label_binarize(labels, classes=list(range(self.num_classes)))

        fig, ax = plt.subplots(figsize=(10, 8))

        colors = plt.cm.Set2(np.linspace(0, 1, self.num_classes))

        for i in range(self.num_classes):
            if labels_bin.shape[1] <= i:
                continue

            fpr, tpr, _ = roc_curve(labels_bin[:, i], probs[:, i])
            roc_auc = auc(fpr, tpr)

            ax.plot(
                fpr, tpr,
                color=colors[i],
                linewidth=2,
                label=f"{self.emotion_names[i]} (AUC = {roc_auc:.3f})",
            )

        # Diagonal reference line
        ax.plot([0, 1], [0, 1], "k--", linewidth=1, alpha=0.5)

        ax.set_xlim([0.0, 1.0])
        ax.set_ylim([0.0, 1.05])
        ax.set_xlabel("False Positive Rate", fontsize=12)
        ax.set_ylabel("True Positive Rate", fontsize=12)
        ax.set_title(f"ROC Curves (One-vs-Rest) — {mode}", fontsize=14, fontweight="bold")
        ax.legend(loc="lower right", fontsize=10)
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        save_path = self.output_dir / f"roc_curves_{mode}.png"
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"  ✓ ROC curves saved: {save_path}")

    def run_ablation_study(self) -> pd.DataFrame:
        """
        Run unimodal baselines and compare with full multimodal model.
        
        Tests:
          1. Text-only (RoBERTa)
          2. Audio-only (CNN1D)
          3. Video-only (ResNet-50)
          4. Full multimodal (all modalities)
        """
        print("\n" + "=" * 60)
        print("  ABLATION STUDY — Unimodal vs. Multimodal")
        print("=" * 60)

        modes = ["text_only", "audio_only", "video_only", "multimodal"]
        results = []

        for mode in modes:
            print(f"\n  ── Testing: {mode} ──")

            labels, preds, probs = self.run_inference(mode=mode)
            metrics = self.print_metrics(labels, preds, mode)

            # Plot for each mode
            self.plot_confusion_matrix(labels, preds, mode)
            self.plot_roc_curves(labels, probs, mode)

            results.append(metrics)

        # Create comparison table
        comparison_df = pd.DataFrame(results)
        cols_order = ["mode", "accuracy", "weighted_f1", "macro_f1",
                      "weighted_precision", "weighted_recall"]
        display_cols = [c for c in cols_order if c in comparison_df.columns]
        comparison_df = comparison_df[display_cols]

        print("\n" + "=" * 60)
        print("  RESULTS COMPARISON TABLE")
        print("=" * 60)
        print()
        print(comparison_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

        # Save results
        results_path = self.output_dir / "ablation_results.csv"
        comparison_df.to_csv(results_path, index=False)
        print(f"\n  ✓ Ablation results saved: {results_path}")

        return comparison_df

    def evaluate_full(self, run_ablation: bool = True):
        """Run complete evaluation pipeline."""
        print("\n" + "━" * 60)
        print("  Full Evaluation Pipeline")
        print("━" * 60)

        # Main evaluation (multimodal)
        print("\n[1/3] Running multimodal evaluation on test set...")
        labels, preds, probs = self.run_inference(mode="multimodal")
        main_metrics = self.print_metrics(labels, preds, mode="multimodal")

        # Confusion matrix
        print("\n[2/3] Generating visualizations...")
        self.plot_confusion_matrix(labels, preds, "multimodal")
        self.plot_roc_curves(labels, probs, "multimodal")

        # Ablation study
        if run_ablation:
            print("\n[3/3] Running ablation study...")
            comparison = self.run_ablation_study()
        else:
            print("\n[3/3] Ablation study skipped (use --ablation to enable)")

        # Save main results
        results_summary = {
            "main_metrics": main_metrics,
            "test_samples": len(labels),
        }
        import json
        with open(self.output_dir / "evaluation_summary.json", "w") as f:
            json.dump(results_summary, f, indent=2, default=str)

        print("\n" + "━" * 60)
        print("  ✓ Evaluation complete!")
        print(f"  Results saved to: {self.output_dir}")
        print("━" * 60)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# ENTRY POINT
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def main():
    parser = argparse.ArgumentParser(description="Evaluate Multimodal Emotion Model")
    parser.add_argument("--config", type=str, default="config.yaml")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/best_model.pt",
                       help="Path to model checkpoint")
    parser.add_argument("--output_dir", type=str, default="results")
    parser.add_argument("--no-ablation", action="store_true",
                       help="Skip unimodal ablation study")
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    args = parser.parse_args()

    # Load config
    config_path = Path(args.config)
    if config_path.exists():
        with open(config_path) as f:
            config = yaml.safe_load(f)
    else:
        config = {}

    # Device
    if args.device:
        device = torch.device(args.device)
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    print("━" * 60)
    print("  Multimodal Emotion Recognition — Evaluation")
    print("━" * 60)
    print(f"  Device:     {device}")
    print(f"  Checkpoint: {args.checkpoint}")

    # Build model
    model = build_model_from_config(config)

    # Load checkpoint
    checkpoint_path = Path(args.checkpoint)
    if checkpoint_path.exists():
        print(f"\n  Loading checkpoint: {args.checkpoint}")
        checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model_state_dict"])
        print(f"  ✓ Loaded model from epoch {checkpoint.get('epoch', '?') + 1}")
        if "metrics" in checkpoint:
            print(f"  ✓ Checkpoint metrics: {checkpoint['metrics']}")
    else:
        print(f"\n  ⚠ Checkpoint not found: {args.checkpoint}")
        print("  → Using randomly initialized model (for pipeline testing)")

    # Load test data
    base_dir = Path(__file__).parent
    eval_cfg = config.get("evaluation", {})
    batch_size = args.batch_size or eval_cfg.get("batch_size", 32)

    try:
        _, _, test_loader, _ = create_dataloaders(
            splits_dir=str(base_dir / "data" / "splits"),
            video_dir=str(base_dir / "data" / "processed" / "video"),
            audio_dir=str(base_dir / "data" / "processed" / "audio"),
            text_dir=str(base_dir / "data" / "processed" / "text"),
            batch_size=batch_size,
            num_workers=2,
        )
        print(f"\n  ✓ Test set: {len(test_loader)} batches")
    except FileNotFoundError as e:
        print(f"\n  ✗ Data not found: {e}")
        print("  → Run preprocessing pipeline first!")
        sys.exit(1)

    # Run evaluation
    evaluator = Evaluator(
        model=model,
        test_loader=test_loader,
        device=device,
        output_dir=args.output_dir,
    )

    run_ablation = not args.no_ablation and eval_cfg.get("run_ablation", True)
    evaluator.evaluate_full(run_ablation=run_ablation)


if __name__ == "__main__":
    main()
