"""
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
VIDEO PREPROCESSOR — Multimodal Emotion Recognition Pipeline
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Processes video files for the emotion recognition pipeline:
  1. Extract frames at configurable FPS (default: 5fps)
  2. Detect faces using MTCNN (facenet-pytorch)
  3. Crop and resize face regions to 224×224
  4. Normalize using ImageNet mean/std
  5. Save as .npy arrays indexed by utterance ID

Usage:
    python preprocess_video.py
    python preprocess_video.py --config config.yaml
    python preprocess_video.py --input_dir data/raw/meld --output_dir data/processed/video
"""

import os
import sys
import argparse
from pathlib import Path
from typing import Optional, List, Tuple

import cv2
import numpy as np
import torch
import yaml
from tqdm import tqdm

# MTCNN for face detection
try:
    from facenet_pytorch import MTCNN
except ImportError:
    print("ERROR: facenet-pytorch not installed. Run: pip install facenet-pytorch")
    sys.exit(1)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# DEFAULT CONFIGURATION
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

DEFAULT_CONFIG = {
    "fps": 5,
    "face_size": 224,
    "max_frames": 15,
    "imagenet_mean": [0.485, 0.456, 0.406],
    "imagenet_std": [0.229, 0.224, 0.225],
}


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# FACE DETECTOR
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

class FaceDetector:
    """
    MTCNN-based face detector with fallback to OpenCV Haar cascades.
    
    Uses facenet-pytorch's MTCNN for high-quality face detection.
    If MTCNN fails (e.g., no face found), falls back to a center crop
    as a last resort to avoid losing data.
    """

    def __init__(self, face_size: int = 224, device: str = "cpu"):
        self.face_size = face_size
        self.device = device

        # Initialize MTCNN detector
        self.mtcnn = MTCNN(
            image_size=face_size,
            margin=20,           # extra pixels around detected face
            min_face_size=20,
            thresholds=[0.6, 0.7, 0.7],
            factor=0.709,
            post_process=False,  # return raw PIL/ndarray, not normalized
            device=device,
        )

        # Fallback: OpenCV Haar Cascade
        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self.haar_cascade = cv2.CascadeClassifier(cascade_path)

    def detect_face(self, frame_rgb: np.ndarray) -> Optional[np.ndarray]:
        """
        Detect and crop the largest face from a frame.
        
        Args:
            frame_rgb: RGB image as numpy array (H, W, 3)
            
        Returns:
            Cropped face as numpy array (face_size, face_size, 3) or None
        """
        # --- Method 1: MTCNN ---
        try:
            # MTCNN expects PIL or RGB numpy array
            boxes, probs = self.mtcnn.detect(frame_rgb)
            if boxes is not None and len(boxes) > 0:
                # Take the face with highest confidence
                best_idx = np.argmax(probs)
                box = boxes[best_idx].astype(int)
                x1, y1, x2, y2 = box

                # Clamp to image bounds
                h, w = frame_rgb.shape[:2]
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(w, x2), min(h, y2)

                if x2 > x1 and y2 > y1:
                    face = frame_rgb[y1:y2, x1:x2]
                    face = cv2.resize(face, (self.face_size, self.face_size))
                    return face
        except Exception:
            pass  # Fall through to backup methods

        # --- Method 2: Haar Cascade Fallback ---
        try:
            gray = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2GRAY)
            faces = self.haar_cascade.detectMultiScale(
                gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30)
            )
            if len(faces) > 0:
                # Take the largest face
                areas = [w * h for (x, y, w, h) in faces]
                best_idx = np.argmax(areas)
                x, y, w, h = faces[best_idx]
                face = frame_rgb[y : y + h, x : x + w]
                face = cv2.resize(face, (self.face_size, self.face_size))
                return face
        except Exception:
            pass

        # --- Method 3: Center Crop Fallback ---
        h, w = frame_rgb.shape[:2]
        crop_size = min(h, w)
        y_start = (h - crop_size) // 2
        x_start = (w - crop_size) // 2
        center_crop = frame_rgb[y_start : y_start + crop_size, x_start : x_start + crop_size]
        return cv2.resize(center_crop, (self.face_size, self.face_size))


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# VIDEO FRAME EXTRACTOR
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def extract_frames_from_video(
    video_path: str,
    target_fps: int = 5,
    max_frames: int = 15,
) -> List[np.ndarray]:
    """
    Extract frames from a video file at a target FPS.
    
    Args:
        video_path: Path to the video file
        target_fps: Frames per second to extract
        max_frames: Maximum number of frames to return
        
    Returns:
        List of RGB frames as numpy arrays (H, W, 3)
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"  ✗ Cannot open video: {video_path}")
        return []

    original_fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if original_fps <= 0:
        original_fps = 30.0  # Default assumption

    # Calculate frame interval for target FPS
    frame_interval = max(1, int(original_fps / target_fps))

    frames = []
    frame_idx = 0

    while cap.isOpened() and len(frames) < max_frames:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx % frame_interval == 0:
            # Convert BGR (OpenCV) to RGB
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(frame_rgb)

        frame_idx += 1

    cap.release()
    return frames


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# FRAME NORMALIZER
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def normalize_frames(
    frames: List[np.ndarray],
    mean: List[float] = None,
    std: List[float] = None,
) -> np.ndarray:
    """
    Normalize face frames using ImageNet statistics.
    
    Args:
        frames: List of face images (face_size, face_size, 3), uint8
        mean: ImageNet channel means
        std: ImageNet channel stds
        
    Returns:
        Normalized array of shape (num_frames, 3, face_size, face_size), float32
    """
    if mean is None:
        mean = DEFAULT_CONFIG["imagenet_mean"]
    if std is None:
        std = DEFAULT_CONFIG["imagenet_std"]

    mean = np.array(mean, dtype=np.float32).reshape(1, 1, 3)
    std = np.array(std, dtype=np.float32).reshape(1, 1, 3)

    normalized = []
    for frame in frames:
        # Convert to float [0, 1]
        f = frame.astype(np.float32) / 255.0
        # Normalize with ImageNet stats
        f = (f - mean) / std
        # Transpose to (C, H, W) for PyTorch
        f = f.transpose(2, 0, 1)
        normalized.append(f)

    return np.array(normalized, dtype=np.float32)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# MAIN PREPROCESSING PIPELINE
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def preprocess_video_directory(
    input_dir: str,
    output_dir: str,
    config: dict = None,
):
    """
    Process all video files in a directory.
    
    For each video file:
      1. Extract frames at target FPS
      2. Detect and crop faces
      3. Normalize with ImageNet stats
      4. Save as .npy (utterance_id → frames array)
    
    Args:
        input_dir: Directory containing video files (.mp4, .avi, etc.)
        output_dir: Directory to save processed .npy arrays
        config: Configuration dictionary
    """
    if config is None:
        config = DEFAULT_CONFIG

    input_path = Path(input_dir)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Gather all video files
    video_extensions = {".mp4", ".avi", ".mov", ".mkv", ".flv", ".wmv"}
    video_files = sorted([
        f for f in input_path.rglob("*")
        if f.suffix.lower() in video_extensions
    ])

    if not video_files:
        print(f"  ⚠ No video files found in {input_dir}")
        print("  → Generating placeholder video features for pipeline testing...")
        _generate_placeholder_features(output_path, config)
        return

    print(f"\n  Found {len(video_files)} video files to process")

    # Initialize face detector
    device = "cuda" if torch.cuda.is_available() else "cpu"
    face_detector = FaceDetector(
        face_size=config.get("face_size", 224),
        device=device,
    )
    print(f"  Using device: {device}")

    # Process each video
    stats = {"total": 0, "success": 0, "no_face": 0, "error": 0}

    for video_file in tqdm(video_files, desc="  Processing videos", ncols=80):
        stats["total"] += 1

        try:
            # Step 1: Extract frames
            frames = extract_frames_from_video(
                str(video_file),
                target_fps=config.get("fps", 5),
                max_frames=config.get("max_frames", 15),
            )

            if not frames:
                stats["error"] += 1
                continue

            # Step 2: Detect and crop faces
            face_frames = []
            for frame in frames:
                face = face_detector.detect_face(frame)
                if face is not None:
                    face_frames.append(face)

            if not face_frames:
                stats["no_face"] += 1
                # Use center crops as fallback (already handled in detect_face)
                continue

            # Step 3: Pad or truncate to max_frames
            max_frames = config.get("max_frames", 15)
            if len(face_frames) < max_frames:
                # Pad by repeating last frame
                while len(face_frames) < max_frames:
                    face_frames.append(face_frames[-1])
            else:
                face_frames = face_frames[:max_frames]

            # Step 4: Normalize
            normalized = normalize_frames(
                face_frames,
                mean=config.get("imagenet_mean"),
                std=config.get("imagenet_std"),
            )

            # Step 5: Save as .npy
            utterance_id = video_file.stem
            save_path = output_path / f"{utterance_id}.npy"
            np.save(save_path, normalized)

            stats["success"] += 1

        except Exception as e:
            stats["error"] += 1
            tqdm.write(f"  ✗ Error processing {video_file.name}: {e}")

    # Print summary
    print(f"\n  ┌─── Video Preprocessing Summary ───┐")
    print(f"  │  Total videos:     {stats['total']:>6d}")
    print(f"  │  Successful:       {stats['success']:>6d}")
    print(f"  │  No face detected: {stats['no_face']:>6d}")
    print(f"  │  Errors:           {stats['error']:>6d}")
    print(f"  │  Output dir:       {output_path}")
    print(f"  └─────────────────────────────────────┘")


def _generate_placeholder_features(output_path: Path, config: dict):
    """
    Generate placeholder video features when no real videos are available.
    This allows the rest of the pipeline to be tested end-to-end.
    """
    import pandas as pd

    base_dir = Path(__file__).parent
    max_frames = config.get("max_frames", 15)
    face_size = config.get("face_size", 224)

    # Try to read MELD CSVs to generate matching utterance IDs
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
                # Create utterance ID from dialogue and utterance indices
                if "Dialogue_ID" in df.columns and "Utterance_ID" in df.columns:
                    for _, row in df.iterrows():
                        uid = f"dia{int(row['Dialogue_ID'])}_utt{int(row['Utterance_ID'])}"
                        utterance_ids.append(uid)
                else:
                    utterance_ids.extend([f"utt_{i}" for i in range(len(df))])
            except Exception:
                pass

    if not utterance_ids:
        # Generate generic IDs for testing
        utterance_ids = [f"utt_{i}" for i in range(100)]

    print(f"  Generating {len(utterance_ids)} placeholder video features...")

    for uid in tqdm(utterance_ids, desc="  Generating placeholders", ncols=80):
        # Random normalized face frames: (max_frames, 3, face_size, face_size)
        features = np.random.randn(max_frames, 3, face_size, face_size).astype(np.float32) * 0.1
        np.save(output_path / f"{uid}.npy", features)

    print(f"  ✓ Generated {len(utterance_ids)} placeholder .npy files")


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# ENTRY POINT
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def main():
    parser = argparse.ArgumentParser(
        description="Video Preprocessor for Emotion Recognition"
    )
    parser.add_argument(
        "--config", type=str, default="config.yaml",
        help="Path to config file",
    )
    parser.add_argument(
        "--input_dir", type=str, default=None,
        help="Input directory with video files (overrides config)",
    )
    parser.add_argument(
        "--output_dir", type=str, default=None,
        help="Output directory for processed features (overrides config)",
    )
    args = parser.parse_args()

    # Load configuration
    config = DEFAULT_CONFIG.copy()
    config_path = Path(args.config)
    if config_path.exists():
        with open(config_path) as f:
            full_config = yaml.safe_load(f)
            if "video" in full_config:
                config.update(full_config["video"])

    # Determine paths
    base_dir = Path(__file__).parent
    input_dir = args.input_dir or str(base_dir / "data" / "raw" / "meld")
    output_dir = args.output_dir or str(base_dir / "data" / "processed" / "video")

    print("━" * 60)
    print("  Video Preprocessor — Emotion Recognition")
    print("━" * 60)
    print(f"  Input:  {input_dir}")
    print(f"  Output: {output_dir}")
    print(f"  Config: FPS={config['fps']}, Face={config['face_size']}px, "
          f"MaxFrames={config['max_frames']}")

    preprocess_video_directory(input_dir, output_dir, config)

    print("\n  ✓ Video preprocessing complete!")


if __name__ == "__main__":
    main()
