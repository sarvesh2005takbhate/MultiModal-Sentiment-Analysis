"""
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
AUDIO PREPROCESSOR — Multimodal Emotion Recognition Pipeline
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Processes audio files for the emotion recognition pipeline:
  1. Extract/load audio at 16kHz mono
  2. Compute features: MFCCs (40 coefficients), mel-spectrogram, chroma, ZCR, RMS energy
  3. Pad/truncate to fixed duration (3 seconds)
  4. Save features as .npy arrays per utterance

Usage:
    python preprocess_audio.py
    python preprocess_audio.py --config config.yaml
    python preprocess_audio.py --input_dir data/raw/meld --output_dir data/processed/audio
"""

import os
import sys
import argparse
import subprocess
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import yaml
from tqdm import tqdm

try:
    import librosa
except ImportError:
    print("ERROR: librosa not installed. Run: pip install librosa")
    sys.exit(1)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# DEFAULT CONFIGURATION
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

DEFAULT_CONFIG = {
    "sample_rate": 16000,
    "duration": 3.0,
    "n_mfcc": 40,
    "n_mels": 128,
    "n_fft": 2048,
    "hop_length": 512,
}


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# AUDIO FEATURE EXTRACTOR
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

class AudioFeatureExtractor:
    """
    Extract comprehensive audio features using librosa.
    
    Features extracted:
      - MFCCs (40 coefficients): Mel-frequency cepstral coefficients
        capture the spectral envelope of speech, crucial for emotion
      - Mel-spectrogram: Full mel-scaled power spectrum
      - Chroma: Pitch class profiles (12 bins)
      - Zero-Crossing Rate (ZCR): Rate of sign changes, indicates 
        voiced vs. unvoiced segments
      - RMS Energy: Root mean square energy, indicates loudness/intensity
    
    All features are computed per-frame and then padded/truncated to 
    ensure consistent shapes across all utterances.
    """

    def __init__(self, config: dict = None):
        self.config = config or DEFAULT_CONFIG
        self.sr = self.config["sample_rate"]
        self.duration = self.config["duration"]
        self.n_mfcc = self.config["n_mfcc"]
        self.n_mels = self.config["n_mels"]
        self.n_fft = self.config["n_fft"]
        self.hop_length = self.config["hop_length"]

        # Calculate expected number of time frames for fixed duration
        self.target_samples = int(self.sr * self.duration)
        self.target_frames = int(np.ceil(self.target_samples / self.hop_length))

    def load_audio(self, audio_path: str) -> Optional[np.ndarray]:
        """
        Load and preprocess audio file.
        
        Args:
            audio_path: Path to audio file (.wav, .mp3, .flac, etc.)
            
        Returns:
            Audio waveform as 1D numpy array, resampled to target SR
        """
        try:
            y, sr = librosa.load(
                audio_path,
                sr=self.sr,
                mono=True,
                duration=self.duration + 0.5,  # slight buffer
            )
            return y
        except Exception as e:
            print(f"  ✗ Failed to load {audio_path}: {e}")
            return None

    def pad_or_truncate(self, y: np.ndarray) -> np.ndarray:
        """Pad with zeros or truncate audio to fixed length."""
        if len(y) > self.target_samples:
            return y[: self.target_samples]
        elif len(y) < self.target_samples:
            return np.pad(y, (0, self.target_samples - len(y)), mode="constant")
        return y

    def pad_feature(self, feature: np.ndarray) -> np.ndarray:
        """Pad or truncate a feature matrix to target_frames along time axis."""
        if feature.ndim == 1:
            feature = feature.reshape(1, -1)

        n_time = feature.shape[1]
        if n_time > self.target_frames:
            return feature[:, : self.target_frames]
        elif n_time < self.target_frames:
            pad_width = self.target_frames - n_time
            return np.pad(feature, ((0, 0), (0, pad_width)), mode="constant")
        return feature

    def extract_features(self, y: np.ndarray) -> Dict[str, np.ndarray]:
        """
        Extract all audio features from a waveform.
        
        Args:
            y: Audio waveform (1D numpy array)
            
        Returns:
            Dictionary with feature name → numpy array mappings
        """
        # Ensure fixed length
        y = self.pad_or_truncate(y)

        features = {}

        # --- MFCCs (40 x T) ---
        mfccs = librosa.feature.mfcc(
            y=y,
            sr=self.sr,
            n_mfcc=self.n_mfcc,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
        )
        # Add delta and delta-delta features for temporal dynamics
        mfccs_delta = librosa.feature.delta(mfccs)
        mfccs_delta2 = librosa.feature.delta(mfccs, order=2)
        features["mfcc"] = self.pad_feature(mfccs)
        features["mfcc_delta"] = self.pad_feature(mfccs_delta)
        features["mfcc_delta2"] = self.pad_feature(mfccs_delta2)

        # --- Mel-Spectrogram (n_mels x T) ---
        mel_spec = librosa.feature.melspectrogram(
            y=y,
            sr=self.sr,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            n_mels=self.n_mels,
        )
        # Convert to log scale (dB)
        mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
        features["mel_spectrogram"] = self.pad_feature(mel_spec_db)

        # --- Chroma (12 x T) ---
        chroma = librosa.feature.chroma_stft(
            y=y,
            sr=self.sr,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
        )
        features["chroma"] = self.pad_feature(chroma)

        # --- Zero-Crossing Rate (1 x T) ---
        zcr = librosa.feature.zero_crossing_rate(
            y=y,
            frame_length=self.n_fft,
            hop_length=self.hop_length,
        )
        features["zcr"] = self.pad_feature(zcr)

        # --- RMS Energy (1 x T) ---
        rms = librosa.feature.rms(
            y=y,
            frame_length=self.n_fft,
            hop_length=self.hop_length,
        )
        features["rms"] = self.pad_feature(rms)

        # --- Combined feature vector for the model ---
        # Stack key features: MFCCs + delta + delta2 + chroma + ZCR + RMS
        # Shape: (40+40+40+12+1+1, T) = (134, T)
        combined = np.concatenate([
            features["mfcc"],
            features["mfcc_delta"],
            features["mfcc_delta2"],
            features["chroma"],
            features["zcr"],
            features["rms"],
        ], axis=0)
        features["combined"] = combined

        return features


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# AUDIO EXTRACTION FROM VIDEO
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def extract_audio_from_video(
    video_path: str,
    output_path: str,
    sample_rate: int = 16000,
) -> bool:
    """
    Extract audio track from a video file using ffmpeg/moviepy.
    
    Args:
        video_path: Path to input video file
        output_path: Path for output .wav file
        sample_rate: Target sample rate
        
    Returns:
        True if extraction was successful
    """
    try:
        # Try ffmpeg directly (faster, more reliable)
        result = subprocess.run(
            [
                "ffmpeg", "-y",
                "-i", video_path,
                "-ac", "1",             # mono
                "-ar", str(sample_rate), # resample
                "-vn",                   # no video
                "-acodec", "pcm_s16le",  # 16-bit WAV
                output_path,
            ],
            capture_output=True,
            timeout=30,
        )
        return result.returncode == 0
    except (FileNotFoundError, subprocess.TimeoutExpired):
        pass

    # Fallback: moviepy
    try:
        from moviepy.editor import VideoFileClip
        clip = VideoFileClip(video_path)
        if clip.audio is not None:
            clip.audio.write_audiofile(
                output_path,
                fps=sample_rate,
                nbytes=2,
                codec="pcm_s16le",
                verbose=False,
                logger=None,
            )
            clip.close()
            return True
        clip.close()
    except Exception as e:
        print(f"  ✗ Failed to extract audio from {video_path}: {e}")

    return False


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# MAIN PREPROCESSING PIPELINE
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def preprocess_audio_directory(
    input_dir: str,
    output_dir: str,
    config: dict = None,
):
    """
    Process all audio files in a directory.
    
    For each audio file:
      1. Load at 16kHz mono
      2. Extract comprehensive audio features
      3. Pad/truncate to fixed duration
      4. Save combined features as .npy
    
    Also handles video files by extracting audio first.
    
    Args:
        input_dir: Directory containing audio/video files
        output_dir: Directory to save processed .npy arrays
        config: Configuration dictionary
    """
    if config is None:
        config = DEFAULT_CONFIG

    input_path = Path(input_dir)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Initialize feature extractor
    extractor = AudioFeatureExtractor(config)

    # Gather all audio and video files
    audio_extensions = {".wav", ".mp3", ".flac", ".ogg", ".m4a"}
    video_extensions = {".mp4", ".avi", ".mov", ".mkv"}
    all_extensions = audio_extensions | video_extensions

    files = sorted([
        f for f in input_path.rglob("*")
        if f.suffix.lower() in all_extensions
    ])

    if not files:
        print(f"  ⚠ No audio/video files found in {input_dir}")
        print("  → Generating placeholder audio features for pipeline testing...")
        _generate_placeholder_features(output_path, config)
        return

    print(f"\n  Found {len(files)} audio/video files to process")

    # Temporary directory for extracted audio
    temp_audio_dir = output_path / "_temp_audio"
    temp_audio_dir.mkdir(exist_ok=True)

    stats = {"total": 0, "success": 0, "error": 0}

    for filepath in tqdm(files, desc="  Processing audio", ncols=80):
        stats["total"] += 1
        utterance_id = filepath.stem

        try:
            # Determine if we need to extract audio from video
            if filepath.suffix.lower() in video_extensions:
                temp_wav = temp_audio_dir / f"{utterance_id}.wav"
                if not extract_audio_from_video(str(filepath), str(temp_wav), config["sample_rate"]):
                    stats["error"] += 1
                    continue
                audio_path = str(temp_wav)
            else:
                audio_path = str(filepath)

            # Load audio
            y = extractor.load_audio(audio_path)
            if y is None or len(y) == 0:
                stats["error"] += 1
                continue

            # Extract features
            features = extractor.extract_features(y)

            # Save combined features
            save_path = output_path / f"{utterance_id}.npy"
            np.save(save_path, features["combined"])

            stats["success"] += 1

        except Exception as e:
            stats["error"] += 1
            tqdm.write(f"  ✗ Error processing {filepath.name}: {e}")

    # Cleanup temp directory
    import shutil
    if temp_audio_dir.exists():
        shutil.rmtree(temp_audio_dir, ignore_errors=True)

    # Print summary
    print(f"\n  ┌─── Audio Preprocessing Summary ───┐")
    print(f"  │  Total files:   {stats['total']:>6d}")
    print(f"  │  Successful:    {stats['success']:>6d}")
    print(f"  │  Errors:        {stats['error']:>6d}")
    print(f"  │  Feature shape: ({extractor.n_mfcc * 3 + 14}, {extractor.target_frames})")
    print(f"  │  Output dir:    {output_path}")
    print(f"  └─────────────────────────────────────┘")


def _generate_placeholder_features(output_path: Path, config: dict):
    """
    Generate placeholder audio features when no real audio is available.
    """
    import pandas as pd

    base_dir = Path(__file__).parent
    extractor = AudioFeatureExtractor(config)

    # Read MELD CSVs for utterance IDs
    csv_files = [
        base_dir / "data" / "raw" / "meld" / "train_sent_emo.csv",
        base_dir / "data" / "raw" / "meld" / "dev_sent_emo.csv",
        base_dir / "data" / "raw" / "meld" / "test_sent_emo.csv",
    ]

    utterance_ids = []
    for csv_file in csv_files:
        if csv_file.exists():
            try:
                df = pd.read_csv(csv_file)
                if "Dialogue_ID" in df.columns and "Utterance_ID" in df.columns:
                    for _, row in df.iterrows():
                        uid = f"dia{int(row['Dialogue_ID'])}_utt{int(row['Utterance_ID'])}"
                        utterance_ids.append(uid)
                else:
                    utterance_ids.extend([f"utt_{i}" for i in range(len(df))])
            except Exception:
                pass

    if not utterance_ids:
        utterance_ids = [f"utt_{i}" for i in range(100)]

    n_features = extractor.n_mfcc * 3 + 14  # MFCCs + deltas + chroma + zcr + rms = 134
    n_frames = extractor.target_frames

    print(f"  Generating {len(utterance_ids)} placeholder audio features...")
    print(f"  Feature shape: ({n_features}, {n_frames})")

    for uid in tqdm(utterance_ids, desc="  Generating placeholders", ncols=80):
        features = np.random.randn(n_features, n_frames).astype(np.float32) * 0.1
        np.save(output_path / f"{uid}.npy", features)

    print(f"  ✓ Generated {len(utterance_ids)} placeholder .npy files")


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# ENTRY POINT
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def main():
    parser = argparse.ArgumentParser(
        description="Audio Preprocessor for Emotion Recognition"
    )
    parser.add_argument(
        "--config", type=str, default="config.yaml",
        help="Path to config file",
    )
    parser.add_argument(
        "--input_dir", type=str, default=None,
        help="Input directory with audio/video files",
    )
    parser.add_argument(
        "--output_dir", type=str, default=None,
        help="Output directory for processed features",
    )
    args = parser.parse_args()

    # Load configuration
    config = DEFAULT_CONFIG.copy()
    config_path = Path(args.config)
    if config_path.exists():
        with open(config_path) as f:
            full_config = yaml.safe_load(f)
            if "audio" in full_config:
                config.update(full_config["audio"])

    # Determine paths
    base_dir = Path(__file__).parent
    input_dir = args.input_dir or str(base_dir / "data" / "raw" / "meld")
    output_dir = args.output_dir or str(base_dir / "data" / "processed" / "audio")

    print("━" * 60)
    print("  Audio Preprocessor — Emotion Recognition")
    print("━" * 60)
    print(f"  Input:  {input_dir}")
    print(f"  Output: {output_dir}")
    print(f"  Config: SR={config['sample_rate']}Hz, Duration={config['duration']}s, "
          f"MFCCs={config['n_mfcc']}")

    preprocess_audio_directory(input_dir, output_dir, config)

    print("\n  ✓ Audio preprocessing complete!")


if __name__ == "__main__":
    main()
