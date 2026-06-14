"""
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
TEXT PREPROCESSOR — Multimodal Emotion Recognition Pipeline
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Processes text/transcript data for the emotion recognition pipeline:
  1. Load transcript CSVs (MELD format)
  2. Tokenize with HuggingFace AutoTokenizer (roberta-base)
  3. Pad/truncate to max length (128 tokens)
  4. Save input_ids and attention_mask tensors

Usage:
    python preprocess_text.py
    python preprocess_text.py --config config.yaml
    python preprocess_text.py --input_dir data/raw/meld --output_dir data/processed/text
"""

import os
import sys
import argparse
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd
import torch
import yaml
from tqdm import tqdm

try:
    from transformers import AutoTokenizer
except ImportError:
    print("ERROR: transformers not installed. Run: pip install transformers")
    sys.exit(1)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# DEFAULT CONFIGURATION
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

DEFAULT_CONFIG = {
    "model_name": "roberta-base",
    "max_length": 128,
}


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# TEXT TOKENIZER
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

class TextProcessor:
    """
    Tokenizes text using a pretrained HuggingFace tokenizer.
    
    Uses RoBERTa tokenizer by default, which:
      - Uses Byte-Pair Encoding (BPE)
      - Adds special tokens: <s> (CLS), </s> (SEP)
      - Handles subword tokenization for unknown words
      
    Output for each utterance:
      - input_ids: Token IDs (max_length,)
      - attention_mask: Binary mask for real vs. padded tokens (max_length,)
    """

    def __init__(self, model_name: str = "roberta-base", max_length: int = 128):
        self.model_name = model_name
        self.max_length = max_length

        print(f"  Loading tokenizer: {model_name}...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        print(f"  ✓ Tokenizer loaded (vocab size: {self.tokenizer.vocab_size:,})")

    def tokenize(self, text: str) -> Dict[str, np.ndarray]:
        """
        Tokenize a single text string.
        
        Args:
            text: Input text (utterance/dialogue line)
            
        Returns:
            Dictionary with 'input_ids' and 'attention_mask' as numpy arrays
        """
        # Clean text
        text = str(text).strip()
        if not text or text.lower() == "nan":
            text = "[empty]"

        # Tokenize with padding and truncation
        encoding = self.tokenizer(
            text,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="np",
        )

        return {
            "input_ids": encoding["input_ids"].squeeze(0).astype(np.int64),
            "attention_mask": encoding["attention_mask"].squeeze(0).astype(np.int64),
        }

    def tokenize_batch(self, texts: List[str]) -> Dict[str, np.ndarray]:
        """
        Tokenize a batch of texts efficiently.
        
        Args:
            texts: List of text strings
            
        Returns:
            Dictionary with batched 'input_ids' and 'attention_mask'
        """
        # Clean all texts
        cleaned = []
        for t in texts:
            t = str(t).strip()
            if not t or t.lower() == "nan":
                t = "[empty]"
            cleaned.append(t)

        encoding = self.tokenizer(
            cleaned,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="np",
        )

        return {
            "input_ids": encoding["input_ids"].astype(np.int64),
            "attention_mask": encoding["attention_mask"].astype(np.int64),
        }


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# MELD CSV PARSER
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def parse_meld_csv(csv_path: str) -> pd.DataFrame:
    """
    Parse a MELD CSV file and extract utterances with metadata.
    
    MELD CSV columns typically include:
      - Sr No., Utterance, Speaker, Emotion, Sentiment, Dialogue_ID, 
        Utterance_ID, Season, Episode, StartTime, EndTime
    
    Args:
        csv_path: Path to MELD CSV file
        
    Returns:
        DataFrame with utterance_id, text, emotion, and metadata
    """
    df = pd.read_csv(csv_path)

    # Standardize column names
    df.columns = df.columns.str.strip()

    # Create unique utterance ID
    if "Dialogue_ID" in df.columns and "Utterance_ID" in df.columns:
        df["utterance_id"] = df.apply(
            lambda row: f"dia{int(row['Dialogue_ID'])}_utt{int(row['Utterance_ID'])}",
            axis=1,
        )
    else:
        df["utterance_id"] = [f"utt_{i}" for i in range(len(df))]

    # Extract text column
    text_col = None
    for col in ["Utterance", "utterance", "text", "Text", "sentence", "Sentence"]:
        if col in df.columns:
            text_col = col
            break

    if text_col is None:
        raise ValueError(f"No text column found in {csv_path}. Columns: {list(df.columns)}")

    df["text"] = df[text_col].fillna("[empty]").astype(str)

    # Extract emotion column
    emotion_col = None
    for col in ["Emotion", "emotion", "label", "Label"]:
        if col in df.columns:
            emotion_col = col
            break

    if emotion_col:
        df["emotion"] = df[emotion_col].str.strip().str.lower()
    else:
        df["emotion"] = "neutral"

    return df


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# MAIN PREPROCESSING PIPELINE
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def preprocess_text_data(
    input_dir: str,
    output_dir: str,
    config: dict = None,
):
    """
    Process all text data from MELD CSV files.
    
    For each utterance:
      1. Tokenize with RoBERTa tokenizer
      2. Pad/truncate to max_length
      3. Save input_ids and attention_mask
    
    Also saves a metadata CSV with utterance_id, text, emotion labels.
    
    Args:
        input_dir: Directory containing MELD CSV files
        output_dir: Directory to save processed tensors
        config: Configuration dictionary
    """
    if config is None:
        config = DEFAULT_CONFIG

    input_path = Path(input_dir)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Initialize tokenizer
    processor = TextProcessor(
        model_name=config.get("model_name", "roberta-base"),
        max_length=config.get("max_length", 128),
    )

    # Find MELD CSV files
    csv_files = sorted(input_path.glob("*_sent_emo.csv"))
    if not csv_files:
        # Broader search
        csv_files = sorted(input_path.glob("*.csv"))

    if not csv_files:
        print(f"  ⚠ No CSV files found in {input_dir}")
        print("  → Generating placeholder text features for pipeline testing...")
        _generate_placeholder_features(output_path, config, processor)
        return

    all_records = []

    for csv_file in csv_files:
        split_name = csv_file.stem.replace("_sent_emo", "")
        print(f"\n  Processing: {csv_file.name} ({split_name})")

        try:
            df = parse_meld_csv(str(csv_file))
            print(f"  → {len(df)} utterances found")
        except Exception as e:
            print(f"  ✗ Error parsing {csv_file.name}: {e}")
            continue

        # Tokenize in batches
        batch_size = 256
        all_input_ids = []
        all_attention_masks = []

        for i in tqdm(range(0, len(df), batch_size),
                       desc=f"  Tokenizing {split_name}", ncols=80):
            batch_texts = df["text"].iloc[i : i + batch_size].tolist()
            batch_tokens = processor.tokenize_batch(batch_texts)
            all_input_ids.append(batch_tokens["input_ids"])
            all_attention_masks.append(batch_tokens["attention_mask"])

        # Stack batches
        input_ids = np.concatenate(all_input_ids, axis=0)
        attention_masks = np.concatenate(all_attention_masks, axis=0)

        # Save per-utterance .npy files
        for idx, (_, row) in enumerate(df.iterrows()):
            uid = row["utterance_id"]
            np.save(
                output_path / f"{uid}_input_ids.npy",
                input_ids[idx],
            )
            np.save(
                output_path / f"{uid}_attention_mask.npy",
                attention_masks[idx],
            )

        # Also save as bulk tensors for efficiency
        np.save(output_path / f"{split_name}_input_ids.npy", input_ids)
        np.save(output_path / f"{split_name}_attention_mask.npy", attention_masks)

        # Collect records for metadata
        for _, row in df.iterrows():
            record = {
                "utterance_id": row["utterance_id"],
                "text": row["text"],
                "emotion": row["emotion"],
                "split": split_name,
            }
            # Include extra metadata if available
            for col in ["Dialogue_ID", "Speaker", "Season", "Episode"]:
                if col in df.columns:
                    record[col.lower()] = row[col]
            all_records.append(record)

        # Print statistics
        print(f"  ✓ Saved {len(df)} tokenized utterances")
        print(f"    Input IDs shape:     {input_ids.shape}")
        print(f"    Attention mask shape: {attention_masks.shape}")

        # Token length statistics
        real_lengths = attention_masks.sum(axis=1)
        print(f"    Token lengths — mean: {real_lengths.mean():.1f}, "
              f"max: {real_lengths.max()}, min: {real_lengths.min()}")

    # Save combined metadata CSV
    if all_records:
        metadata_df = pd.DataFrame(all_records)
        metadata_path = output_path / "metadata.csv"
        metadata_df.to_csv(metadata_path, index=False)
        print(f"\n  ✓ Saved metadata: {metadata_path}")
        print(f"    Total utterances: {len(metadata_df)}")

        # Emotion distribution
        print(f"\n  ┌─── Emotion Distribution ───┐")
        for emotion, count in metadata_df["emotion"].value_counts().items():
            pct = count / len(metadata_df) * 100
            print(f"  │    {emotion:<12s} {count:>5d} ({pct:5.1f}%)")
        print(f"  └──────────────────────────────┘")


def _generate_placeholder_features(output_path: Path, config: dict, processor: TextProcessor):
    """
    Generate placeholder text features when no real CSVs are available.
    """
    max_length = config.get("max_length", 128)
    emotions = ["neutral", "surprise", "fear", "sadness", "joy", "disgust", "anger"]
    sample_texts = [
        "I'm so happy to see you today!",
        "That's really sad, I'm sorry.",
        "I can't believe this happened! This is outrageous!",
        "Yeah, whatever. It's fine.",
        "Oh my god! I didn't see that coming!",
        "Eww, that's disgusting.",
        "I'm terrified of what might happen next.",
        "We should go grab some coffee.",
        "How could you do this to me?!",
        "This is the best day of my life!",
    ]

    records = []
    n_samples = 100

    print(f"  Generating {n_samples} placeholder text features...")

    for i in tqdm(range(n_samples), desc="  Generating placeholders", ncols=80):
        text = sample_texts[i % len(sample_texts)]
        emotion = emotions[i % len(emotions)]
        uid = f"utt_{i}"

        tokens = processor.tokenize(text)
        np.save(output_path / f"{uid}_input_ids.npy", tokens["input_ids"])
        np.save(output_path / f"{uid}_attention_mask.npy", tokens["attention_mask"])

        records.append({
            "utterance_id": uid,
            "text": text,
            "emotion": emotion,
            "split": "train" if i < 70 else ("dev" if i < 85 else "test"),
        })

    metadata_df = pd.DataFrame(records)
    metadata_df.to_csv(output_path / "metadata.csv", index=False)
    print(f"  ✓ Generated {n_samples} placeholder text features")


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# ENTRY POINT
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def main():
    parser = argparse.ArgumentParser(
        description="Text Preprocessor for Emotion Recognition"
    )
    parser.add_argument(
        "--config", type=str, default="config.yaml",
        help="Path to config file",
    )
    parser.add_argument(
        "--input_dir", type=str, default=None,
        help="Input directory with CSV transcript files",
    )
    parser.add_argument(
        "--output_dir", type=str, default=None,
        help="Output directory for processed text features",
    )
    args = parser.parse_args()

    # Load configuration
    config = DEFAULT_CONFIG.copy()
    config_path = Path(args.config)
    if config_path.exists():
        with open(config_path) as f:
            full_config = yaml.safe_load(f)
            if "text" in full_config:
                config.update(full_config["text"])

    # Determine paths
    base_dir = Path(__file__).parent
    input_dir = args.input_dir or str(base_dir / "data" / "raw" / "meld")
    output_dir = args.output_dir or str(base_dir / "data" / "processed" / "text")

    print("━" * 60)
    print("  Text Preprocessor — Emotion Recognition")
    print("━" * 60)
    print(f"  Input:  {input_dir}")
    print(f"  Output: {output_dir}")
    print(f"  Config: Model={config['model_name']}, MaxLen={config['max_length']}")

    preprocess_text_data(input_dir, output_dir, config)

    print("\n  ✓ Text preprocessing complete!")


if __name__ == "__main__":
    main()
