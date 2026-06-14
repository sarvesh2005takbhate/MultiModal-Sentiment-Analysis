"""
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
DATA DOWNLOADER — Multimodal Emotion Recognition Pipeline
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Downloads and prepares benchmark datasets:
  1. MELD (Multimodal EmotionLines Dataset) — primary dataset
  2. RAVDESS — secondary audio-visual emotion dataset
  3. FER2013 — secondary facial expression dataset

Creates the required folder structure and verifies downloads.

Usage:
    python data_downloader.py                  # Download all datasets
    python data_downloader.py --dataset meld   # Download only MELD
    python data_downloader.py --dataset ravdess
    python data_downloader.py --dataset fer2013
"""

import os
import sys
import hashlib
import zipfile
import tarfile
import argparse
import subprocess
from pathlib import Path
from collections import Counter

import requests
import pandas as pd
from tqdm import tqdm


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# CONSTANTS
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
SPLITS_DIR = DATA_DIR / "splits"

# MELD dataset Google Drive file IDs (official release)
MELD_URLS = {
    "train": {
        "url": "https://huggingface.co/datasets/declare-lab/MELD/resolve/main/data/MELD.Raw.tar.gz",
        "filename": "MELD.Raw.tar.gz",
    },
    "train_csv": {
        "url": "https://raw.githubusercontent.com/declare-lab/MELD/master/data/MELD/train_sent_emo.csv",
        "filename": "train_sent_emo.csv",
    },
    "dev_csv": {
        "url": "https://raw.githubusercontent.com/declare-lab/MELD/master/data/MELD/dev_sent_emo.csv",
        "filename": "dev_sent_emo.csv",
    },
    "test_csv": {
        "url": "https://raw.githubusercontent.com/declare-lab/MELD/master/data/MELD/test_sent_emo.csv",
        "filename": "test_sent_emo.csv",
    },
}

# RAVDESS — hosted on Zenodo
RAVDESS_URL = "https://zenodo.org/records/1188976/files/Audio_Speech_Actors_01-24.zip"
RAVDESS_VIDEO_URL = "https://zenodo.org/records/1188976/files/Video_Speech_Actor_01.zip"

# RAVDESS emotion mapping (file naming convention)
RAVDESS_EMOTIONS = {
    "01": "neutral",
    "02": "calm",
    "03": "happy",
    "04": "sad",
    "05": "angry",
    "06": "fearful",
    "07": "disgust",
    "08": "surprised",
}


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# UTILITY FUNCTIONS
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def create_directory_structure():
    """Create the required folder structure for the project."""
    dirs = [
        RAW_DIR / "meld",
        RAW_DIR / "ravdess",
        RAW_DIR / "fer2013",
        PROCESSED_DIR / "video",
        PROCESSED_DIR / "audio",
        PROCESSED_DIR / "text",
        SPLITS_DIR,
    ]
    for d in dirs:
        d.mkdir(parents=True, exist_ok=True)
        print(f"  ✓ Created: {d.relative_to(BASE_DIR)}")


def compute_md5(filepath: Path, chunk_size: int = 8192) -> str:
    """Compute MD5 checksum of a file for verification."""
    md5 = hashlib.md5()
    with open(filepath, "rb") as f:
        while chunk := f.read(chunk_size):
            md5.update(chunk)
    return md5.hexdigest()


def download_file(url: str, dest: Path, description: str = "") -> bool:
    """
    Download a file from URL with progress bar.
    Returns True if download was successful, False otherwise.
    """
    if dest.exists():
        print(f"  ⊘ Already exists: {dest.name}")
        return True

    desc = description or dest.name
    try:
        response = requests.get(url, stream=True, timeout=60)
        response.raise_for_status()
        total = int(response.headers.get("content-length", 0))

        with open(dest, "wb") as f, tqdm(
            total=total,
            unit="B",
            unit_scale=True,
            desc=f"  ↓ {desc}",
            ncols=80,
        ) as pbar:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)
                pbar.update(len(chunk))

        print(f"  ✓ Downloaded: {dest.name} ({dest.stat().st_size / 1e6:.1f} MB)")
        return True

    except requests.RequestException as e:
        print(f"  ✗ Failed to download {desc}: {e}")
        if dest.exists():
            dest.unlink()
        return False


def extract_archive(archive_path: Path, extract_to: Path):
    """Extract zip or tar.gz archives."""
    print(f"  ⟳ Extracting: {archive_path.name}...")

    if archive_path.suffix == ".zip":
        with zipfile.ZipFile(archive_path, "r") as zf:
            zf.extractall(extract_to)
    elif archive_path.name.endswith(".tar.gz") or archive_path.name.endswith(".tgz"):
        with tarfile.open(archive_path, "r:gz") as tf:
            tf.extractall(extract_to)
    elif archive_path.name.endswith(".tar"):
        with tarfile.open(archive_path, "r") as tf:
            tf.extractall(extract_to)
    else:
        print(f"  ✗ Unknown archive format: {archive_path.suffix}")
        return

    print(f"  ✓ Extracted to: {extract_to.relative_to(BASE_DIR)}")


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# DATASET DOWNLOADERS
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def download_meld():
    """
    Download the MELD (Multimodal EmotionLines Dataset).
    
    MELD contains ~13,000 utterances from the TV show Friends,
    annotated with 7 emotion labels: neutral, surprise, fear,
    sadness, joy, disgust, anger.
    
    We download:
      1. CSV annotation files (train/dev/test splits)
      2. Raw video/audio archive from HuggingFace mirror
    """
    print("\n" + "=" * 60)
    print("  MELD — Multimodal EmotionLines Dataset")
    print("=" * 60)

    meld_dir = RAW_DIR / "meld"
    meld_dir.mkdir(parents=True, exist_ok=True)

    # --- Download CSV annotation files ---
    print("\n[1/2] Downloading annotation CSVs...")
    csv_success = True
    for split_name, info in MELD_URLS.items():
        if split_name == "train":
            continue  # Handle tar.gz separately
        dest = meld_dir / info["filename"]
        if not download_file(info["url"], dest, f"MELD {split_name}"):
            csv_success = False

    # --- Download raw video/audio data ---
    print("\n[2/2] Downloading raw video/audio archive...")
    archive_dest = meld_dir / MELD_URLS["train"]["filename"]
    
    # Try HuggingFace mirror first; fall back to gdown for Google Drive
    if not archive_dest.exists():
        success = download_file(
            MELD_URLS["train"]["url"],
            archive_dest,
            "MELD Raw Archive",
        )
        if success and archive_dest.exists():
            extract_archive(archive_dest, meld_dir)
        elif not success:
            print("  ⚠ Large archive download failed. Trying gdown...")
            try:
                import gdown
                # Official MELD Google Drive ID
                gdown.download(
                    id="1ugoMPfaGkcZ6gMb2bRnMGq0P5rISHMOk",
                    output=str(archive_dest),
                    quiet=False,
                )
                if archive_dest.exists():
                    extract_archive(archive_dest, meld_dir)
            except Exception as e:
                print(f"  ✗ gdown also failed: {e}")
                print("  → Manual download: https://affective-meld.github.io/")
    else:
        print(f"  ⊘ Archive already exists: {archive_dest.name}")

    # --- Print dataset statistics ---
    print_meld_stats(meld_dir)


def print_meld_stats(meld_dir: Path):
    """Print MELD dataset statistics from CSV files."""
    print("\n  ┌─── MELD Dataset Statistics ───┐")
    total_samples = 0
    total_counter = Counter()

    for csv_name in ["train_sent_emo.csv", "dev_sent_emo.csv", "test_sent_emo.csv"]:
        csv_path = meld_dir / csv_name
        if not csv_path.exists():
            print(f"  │  {csv_name}: NOT FOUND")
            continue

        try:
            df = pd.read_csv(csv_path)
            split_label = csv_name.replace("_sent_emo.csv", "").upper()
            n = len(df)
            total_samples += n

            # Emotion distribution
            if "Emotion" in df.columns:
                emotion_counts = df["Emotion"].value_counts()
                total_counter.update(df["Emotion"].values)
                print(f"  │  {split_label}: {n:,} utterances")
                for emo, cnt in emotion_counts.items():
                    pct = cnt / n * 100
                    print(f"  │    {emo:<12s} {cnt:>5d} ({pct:5.1f}%)")
            else:
                print(f"  │  {split_label}: {n:,} samples (no Emotion column)")
        except Exception as e:
            print(f"  │  Error reading {csv_name}: {e}")

    print(f"  │")
    print(f"  │  TOTAL: {total_samples:,} utterances")
    print(f"  └────────────────────────────────┘")


def download_ravdess():
    """
    Download the RAVDESS dataset.
    
    Ryerson Audio-Visual Database of Emotional Speech and Song.
    Contains 7356 files from 24 professional actors (12 male, 12 female).
    
    Emotion labels are encoded in the filename:
      01=neutral, 02=calm, 03=happy, 04=sad,
      05=angry, 06=fearful, 07=disgust, 08=surprised
    """
    print("\n" + "=" * 60)
    print("  RAVDESS — Ryerson Audio-Visual Database")
    print("=" * 60)

    ravdess_dir = RAW_DIR / "ravdess"
    ravdess_dir.mkdir(parents=True, exist_ok=True)

    # Download audio speech files
    print("\n[1/1] Downloading RAVDESS Audio Speech files...")
    audio_zip = ravdess_dir / "Audio_Speech_Actors_01-24.zip"
    if download_file(RAVDESS_URL, audio_zip, "RAVDESS Audio Speech"):
        if audio_zip.exists():
            extract_archive(audio_zip, ravdess_dir)

    # Print statistics
    print_ravdess_stats(ravdess_dir)


def print_ravdess_stats(ravdess_dir: Path):
    """Print RAVDESS dataset statistics from file structure."""
    print("\n  ┌─── RAVDESS Dataset Statistics ──┐")

    all_files = list(ravdess_dir.rglob("*.wav"))
    if not all_files:
        print("  │  No .wav files found yet.")
        print("  └──────────────────────────────────┘")
        return

    emotion_counter = Counter()
    for f in all_files:
        # RAVDESS filename format: 03-01-XX-01-01-01-01.wav
        # XX is the emotion code (3rd segment)
        parts = f.stem.split("-")
        if len(parts) >= 3:
            emo_code = parts[2]
            emo_name = RAVDESS_EMOTIONS.get(emo_code, f"unknown({emo_code})")
            emotion_counter[emo_name] += 1

    total = sum(emotion_counter.values())
    print(f"  │  Total files: {total:,}")
    for emo, cnt in sorted(emotion_counter.items(), key=lambda x: -x[1]):
        pct = cnt / total * 100
        print(f"  │    {emo:<12s} {cnt:>5d} ({pct:5.1f}%)")
    print(f"  └──────────────────────────────────┘")


def download_fer2013():
    """
    Download FER2013 (Facial Expression Recognition 2013).
    
    Contains 35,887 grayscale 48x48 face images with 7 emotion labels:
    angry, disgust, fear, happy, sad, surprise, neutral.
    
    NOTE: FER2013 is available on Kaggle. This requires the Kaggle API 
    to be configured (kaggle.json in ~/.kaggle/).
    If Kaggle API is not available, we provide instructions for manual download.
    """
    print("\n" + "=" * 60)
    print("  FER2013 — Facial Expression Recognition")
    print("=" * 60)

    fer_dir = RAW_DIR / "fer2013"
    fer_dir.mkdir(parents=True, exist_ok=True)

    # Check if already downloaded
    if (fer_dir / "train").exists() or (fer_dir / "fer2013.csv").exists():
        print("  ⊘ FER2013 data already exists.")
        print_fer2013_stats(fer_dir)
        return

    # Try Kaggle API download
    print("\n[1/1] Attempting Kaggle API download...")
    try:
        result = subprocess.run(
            ["kaggle", "datasets", "download", "-d", "msambare/fer2013",
             "-p", str(fer_dir), "--unzip"],
            capture_output=True,
            text=True,
            timeout=300,
        )
        if result.returncode == 0:
            print("  ✓ Downloaded FER2013 via Kaggle API")
        else:
            raise RuntimeError(result.stderr)
    except (FileNotFoundError, RuntimeError, subprocess.TimeoutExpired) as e:
        print(f"  ⚠ Kaggle API not available or failed: {e}")
        print()
        print("  ┌─── Manual Download Instructions ───┐")
        print("  │                                      │")
        print("  │  1. Go to: https://www.kaggle.com/   │")
        print("  │     datasets/msambare/fer2013        │")
        print("  │  2. Download and unzip to:           │")
        print(f"  │     {fer_dir.relative_to(BASE_DIR):<37s}│")
        print("  │  3. Expected structure:              │")
        print("  │     fer2013/train/<emotion>/          │")
        print("  │     fer2013/test/<emotion>/           │")
        print("  │                                      │")
        print("  │  OR install Kaggle API:              │")
        print("  │     pip install kaggle               │")
        print("  │     Place kaggle.json in ~/.kaggle/  │")
        print("  └──────────────────────────────────────┘")

    print_fer2013_stats(fer_dir)


def print_fer2013_stats(fer_dir: Path):
    """Print FER2013 dataset statistics."""
    print("\n  ┌─── FER2013 Dataset Statistics ──┐")

    for split in ["train", "test"]:
        split_dir = fer_dir / split
        if not split_dir.exists():
            continue

        print(f"  │  {split.upper()} split:")
        total_split = 0
        for emo_dir in sorted(split_dir.iterdir()):
            if emo_dir.is_dir():
                count = len(list(emo_dir.glob("*.jpg")) + list(emo_dir.glob("*.png")))
                total_split += count
                print(f"  │    {emo_dir.name:<12s} {count:>5d}")
        print(f"  │    {'TOTAL':<12s} {total_split:>5d}")

    # Check for CSV format
    csv_path = fer_dir / "fer2013.csv"
    if csv_path.exists():
        try:
            df = pd.read_csv(csv_path)
            print(f"  │  CSV format: {len(df):,} samples")
        except Exception:
            pass

    print(f"  └──────────────────────────────────┘")


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# MAIN ENTRY POINT
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def main():
    parser = argparse.ArgumentParser(
        description="Download datasets for Multimodal Emotion Recognition",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    python data_downloader.py              # Download all datasets
    python data_downloader.py --dataset meld
    python data_downloader.py --dataset ravdess
    python data_downloader.py --dataset fer2013
        """,
    )
    parser.add_argument(
        "--dataset",
        type=str,
        choices=["meld", "ravdess", "fer2013", "all"],
        default="all",
        help="Which dataset to download (default: all)",
    )
    args = parser.parse_args()

    print("━" * 60)
    print("  Multimodal Emotion Recognition — Data Downloader")
    print("━" * 60)

    # Step 1: Create folder structure
    print("\n[SETUP] Creating directory structure...")
    create_directory_structure()

    # Step 2: Download requested datasets
    if args.dataset in ("meld", "all"):
        download_meld()

    if args.dataset in ("ravdess", "all"):
        download_ravdess()

    if args.dataset in ("fer2013", "all"):
        download_fer2013()

    print("\n" + "━" * 60)
    print("  Download complete! Check data/raw/ for downloaded files.")
    print("━" * 60)


if __name__ == "__main__":
    main()
