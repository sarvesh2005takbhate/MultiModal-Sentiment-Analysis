"""
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
INFERENCE DEMO — Multimodal Emotion Recognition
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

End-to-end inference on a new video file:
  1. Extracts audio track from the video
  2. Extracts and processes face frames
  3. Generates a transcript using OpenAI Whisper
  4. Runs the full multimodal pipeline
  5. Prints predicted emotion + confidence scores for all 7 classes

Usage:
    python inference.py --video path/to/video.mp4
    python inference.py --video path/to/video.mp4 --checkpoint checkpoints/best_model.pt
    python inference.py --video path/to/video.mp4 --device cuda
"""

import os
import sys
import argparse
import tempfile
import subprocess
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import yaml

# Local imports
from model.multimodal_emotion_model import MultimodalEmotionModel, build_model_from_config
from build_dataset import ID_TO_EMOTION


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# VIDEO/AUDIO EXTRACTION
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def extract_audio_from_video(video_path: str, output_wav: str, sample_rate: int = 16000) -> bool:
    """
    Extract audio track from video using ffmpeg.
    
    Args:
        video_path: Path to input video
        output_wav: Path for output WAV file
        sample_rate: Target sample rate (16kHz)
        
    Returns:
        True if successful
    """
    try:
        result = subprocess.run(
            [
                "ffmpeg", "-y",
                "-i", video_path,
                "-ac", "1",
                "-ar", str(sample_rate),
                "-vn",
                "-acodec", "pcm_s16le",
                output_wav,
            ],
            capture_output=True,
            timeout=60,
        )
        return result.returncode == 0
    except (FileNotFoundError, subprocess.TimeoutExpired):
        # Fallback: moviepy
        try:
            from moviepy.editor import VideoFileClip
            clip = VideoFileClip(video_path)
            if clip.audio is not None:
                clip.audio.write_audiofile(
                    output_wav, fps=sample_rate, nbytes=2,
                    codec="pcm_s16le", verbose=False, logger=None,
                )
                clip.close()
                return True
            clip.close()
        except Exception as e:
            print(f"  ✗ Audio extraction failed: {e}")
        return False


def extract_face_frames(
    video_path: str,
    fps: int = 5,
    max_frames: int = 15,
    face_size: int = 224,
) -> Optional[np.ndarray]:
    """
    Extract and process face frames from a video.
    
    Args:
        video_path: Path to video file
        fps: Target frames per second
        max_frames: Maximum number of frames
        face_size: Size to resize faces to
        
    Returns:
        Normalized face frames (max_frames, 3, face_size, face_size) or None
    """
    import cv2

    try:
        from facenet_pytorch import MTCNN
        device = "cuda" if torch.cuda.is_available() else "cpu"
        mtcnn = MTCNN(
            image_size=face_size, margin=20,
            min_face_size=20, device=device,
        )
    except ImportError:
        mtcnn = None
        print("  ⚠ facenet-pytorch not available, using center crops")

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"  ✗ Cannot open video: {video_path}")
        return None

    original_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frame_interval = max(1, int(original_fps / fps))

    frames = []
    frame_idx = 0

    while cap.isOpened() and len(frames) < max_frames:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx % frame_interval == 0:
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            # Try MTCNN face detection
            face = None
            if mtcnn is not None:
                try:
                    boxes, probs = mtcnn.detect(frame_rgb)
                    if boxes is not None and len(boxes) > 0:
                        best_idx = np.argmax(probs)
                        box = boxes[best_idx].astype(int)
                        x1, y1, x2, y2 = box
                        h, w = frame_rgb.shape[:2]
                        x1, y1 = max(0, x1), max(0, y1)
                        x2, y2 = min(w, x2), min(h, y2)
                        if x2 > x1 and y2 > y1:
                            face = frame_rgb[y1:y2, x1:x2]
                            face = cv2.resize(face, (face_size, face_size))
                except Exception:
                    pass

            # Fallback: center crop
            if face is None:
                h, w = frame_rgb.shape[:2]
                crop = min(h, w)
                y_s = (h - crop) // 2
                x_s = (w - crop) // 2
                face = frame_rgb[y_s:y_s + crop, x_s:x_s + crop]
                face = cv2.resize(face, (face_size, face_size))

            frames.append(face)
        frame_idx += 1

    cap.release()

    if not frames:
        return None

    # Pad to max_frames
    while len(frames) < max_frames:
        frames.append(frames[-1])
    frames = frames[:max_frames]

    # Normalize with ImageNet stats
    mean = np.array([0.485, 0.456, 0.406]).reshape(1, 1, 3)
    std = np.array([0.229, 0.224, 0.225]).reshape(1, 1, 3)

    normalized = []
    for f in frames:
        f = f.astype(np.float32) / 255.0
        f = (f - mean) / std
        f = f.transpose(2, 0, 1)  # (3, H, W)
        normalized.append(f)

    return np.array(normalized, dtype=np.float32)


def extract_audio_features(
    wav_path: str,
    sample_rate: int = 16000,
    duration: float = 3.0,
    n_mfcc: int = 40,
    n_fft: int = 2048,
    hop_length: int = 512,
) -> Optional[np.ndarray]:
    """
    Extract audio features (MFCCs + deltas + chroma + ZCR + RMS).
    
    Args:
        wav_path: Path to WAV file
        sample_rate: Target sample rate
        duration: Fixed duration in seconds
        
    Returns:
        Combined audio features (134, T) or None
    """
    try:
        import librosa
    except ImportError:
        print("  ✗ librosa not installed")
        return None

    try:
        y, sr = librosa.load(wav_path, sr=sample_rate, mono=True, duration=duration + 0.5)
    except Exception as e:
        print(f"  ✗ Failed to load audio: {e}")
        return None

    # Pad/truncate
    target_samples = int(sample_rate * duration)
    if len(y) > target_samples:
        y = y[:target_samples]
    elif len(y) < target_samples:
        y = np.pad(y, (0, target_samples - len(y)))

    target_frames = int(np.ceil(target_samples / hop_length))

    def pad_feat(feat):
        if feat.ndim == 1:
            feat = feat.reshape(1, -1)
        if feat.shape[1] > target_frames:
            return feat[:, :target_frames]
        elif feat.shape[1] < target_frames:
            return np.pad(feat, ((0, 0), (0, target_frames - feat.shape[1])))
        return feat

    # Extract features
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc, n_fft=n_fft, hop_length=hop_length)
    mfcc_d = librosa.feature.delta(mfcc)
    mfcc_d2 = librosa.feature.delta(mfcc, order=2)
    chroma = librosa.feature.chroma_stft(y=y, sr=sr, n_fft=n_fft, hop_length=hop_length)
    zcr = librosa.feature.zero_crossing_rate(y=y, frame_length=n_fft, hop_length=hop_length)
    rms = librosa.feature.rms(y=y, frame_length=n_fft, hop_length=hop_length)

    combined = np.concatenate([
        pad_feat(mfcc), pad_feat(mfcc_d), pad_feat(mfcc_d2),
        pad_feat(chroma), pad_feat(zcr), pad_feat(rms),
    ], axis=0)

    return combined.astype(np.float32)


def transcribe_audio(wav_path: str) -> str:
    """
    Transcribe audio using OpenAI Whisper.
    
    Args:
        wav_path: Path to WAV file
        
    Returns:
        Transcribed text
    """
    try:
        import whisper
        print("  ⟳ Loading Whisper model (base)...")
        model = whisper.load_model("base")
        print("  ⟳ Transcribing audio...")
        result = model.transcribe(wav_path, language="en")
        transcript = result["text"].strip()
        print(f"  ✓ Transcript: \"{transcript}\"")
        return transcript
    except ImportError:
        print("  ⚠ openai-whisper not installed, using placeholder text")
        return "This is a placeholder transcript."
    except Exception as e:
        print(f"  ⚠ Whisper transcription failed: {e}")
        return "Transcription failed."


def tokenize_text(
    text: str,
    model_name: str = "roberta-base",
    max_length: int = 128,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Tokenize text with RoBERTa tokenizer.
    
    Args:
        text: Input text
        model_name: HuggingFace model name
        max_length: Maximum token length
        
    Returns:
        Tuple of (input_ids, attention_mask)
    """
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    encoding = tokenizer(
        text,
        max_length=max_length,
        padding="max_length",
        truncation=True,
        return_tensors="np",
    )

    return (
        encoding["input_ids"].squeeze(0).astype(np.int64),
        encoding["attention_mask"].squeeze(0).astype(np.int64),
    )


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# INFERENCE PIPELINE
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def run_inference(
    video_path: str,
    model: MultimodalEmotionModel,
    device: torch.device,
    config: dict = None,
) -> Dict[str, float]:
    """
    Run complete multimodal inference on a video file.
    
    Pipeline:
      1. Extract audio → WAV file
      2. Extract face frames → normalized tensor
      3. Transcribe audio → text (Whisper)
      4. Tokenize text → input_ids + attention_mask
      5. Forward pass through model
      6. Return emotion predictions
      
    Args:
        video_path: Path to input video
        model: Trained MultimodalEmotionModel
        device: Torch device
        config: Optional configuration
        
    Returns:
        Dictionary of emotion → confidence score
    """
    if config is None:
        config = {}

    video_cfg = config.get("video", {})
    audio_cfg = config.get("audio", {})
    text_cfg = config.get("text", {})

    print(f"\n  ┌─── Processing Video ───┐")
    print(f"  │  Input: {video_path}")

    with tempfile.TemporaryDirectory() as tmp_dir:
        # Step 1: Extract audio
        print(f"  │")
        print(f"  │  [1/5] Extracting audio...")
        wav_path = os.path.join(tmp_dir, "audio.wav")
        sample_rate = audio_cfg.get("sample_rate", 16000)
        audio_ok = extract_audio_from_video(video_path, wav_path, sample_rate)

        if audio_ok:
            print(f"  │  ✓ Audio extracted")
        else:
            print(f"  │  ⚠ Audio extraction failed")

        # Step 2: Extract face frames
        print(f"  │  [2/5] Extracting face frames...")
        video_features = extract_face_frames(
            video_path,
            fps=video_cfg.get("fps", 5),
            max_frames=video_cfg.get("max_frames", 15),
            face_size=video_cfg.get("face_size", 224),
        )

        if video_features is not None:
            print(f"  │  ✓ {video_features.shape[0]} face frames extracted")
        else:
            print(f"  │  ⚠ No face frames extracted")

        # Step 3: Transcribe audio
        print(f"  │  [3/5] Transcribing audio (Whisper)...")
        if audio_ok and os.path.exists(wav_path):
            transcript = transcribe_audio(wav_path)
        else:
            transcript = "Unable to transcribe."

        # Step 4: Tokenize text
        print(f"  │  [4/5] Tokenizing transcript...")
        model_name = text_cfg.get("model_name", "roberta-base")
        max_length = text_cfg.get("max_length", 128)
        input_ids, attention_mask = tokenize_text(transcript, model_name, max_length)
        print(f"  │  ✓ Tokenized ({attention_mask.sum()} tokens)")

        # Step 5: Run model inference
        print(f"  │  [5/5] Running multimodal inference...")

        model.eval()
        with torch.no_grad():
            # Prepare tensors (add batch dimension)
            text_ids = torch.tensor(input_ids, dtype=torch.long).unsqueeze(0).to(device)
            text_mask = torch.tensor(attention_mask, dtype=torch.long).unsqueeze(0).to(device)

            audio_tensor = None
            if audio_ok and os.path.exists(wav_path):
                audio_features = extract_audio_features(
                    wav_path,
                    sample_rate=sample_rate,
                    duration=audio_cfg.get("duration", 3.0),
                )
                if audio_features is not None:
                    audio_tensor = torch.tensor(audio_features).unsqueeze(0).to(device)

            video_tensor = None
            if video_features is not None:
                video_tensor = torch.tensor(video_features).unsqueeze(0).to(device)

            # Forward pass
            logits = model(text_ids, text_mask, audio_tensor, video_tensor)
            probs = torch.softmax(logits, dim=-1).squeeze(0).cpu().numpy()

    # Build results
    results = {}
    for i in range(len(probs)):
        emotion = ID_TO_EMOTION.get(i, f"class_{i}")
        results[emotion] = float(probs[i])

    # Print results
    predicted_class = max(results, key=results.get)
    predicted_confidence = results[predicted_class]

    print(f"  │")
    print(f"  │  ┌─── PREDICTION ───┐")
    print(f"  │  │")
    print(f"  │  │  🎯 Predicted Emotion: {predicted_class.upper()}")
    print(f"  │  │  📊 Confidence: {predicted_confidence:.1%}")
    print(f"  │  │")
    print(f"  │  │  All scores:")

    # Sort by confidence
    sorted_results = sorted(results.items(), key=lambda x: -x[1])
    for emotion, score in sorted_results:
        bar_len = int(score * 30)
        bar = "█" * bar_len + "░" * (30 - bar_len)
        marker = " ◄" if emotion == predicted_class else ""
        print(f"  │  │  {emotion:<12s} {score:6.1%} {bar}{marker}")

    print(f"  │  │")
    print(f"  │  │  Transcript: \"{transcript[:60]}{'...' if len(transcript) > 60 else ''}\"")
    print(f"  │  └────────────────────┘")
    print(f"  └──────────────────────────┘")

    return results


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# ENTRY POINT
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def main():
    parser = argparse.ArgumentParser(
        description="Inference Demo — Multimodal Emotion Recognition",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Example:
    python inference.py --video sample_video.mp4
    python inference.py --video clip.mp4 --checkpoint checkpoints/best_model.pt --device cuda
        """,
    )
    parser.add_argument(
        "--video", type=str, required=True,
        help="Path to input video file",
    )
    parser.add_argument(
        "--checkpoint", type=str, default="checkpoints/best_model.pt",
        help="Path to model checkpoint",
    )
    parser.add_argument("--config", type=str, default="config.yaml")
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    # Validate video path
    if not os.path.exists(args.video):
        print(f"  ✗ Video file not found: {args.video}")
        sys.exit(1)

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
    print("  Multimodal Emotion Recognition — Inference Demo")
    print("━" * 60)
    print(f"  Video:      {args.video}")
    print(f"  Checkpoint: {args.checkpoint}")
    print(f"  Device:     {device}")

    # Build and load model
    print("\n  Loading model...")
    model = build_model_from_config(config)

    checkpoint_path = Path(args.checkpoint)
    if checkpoint_path.exists():
        checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model_state_dict"])
        print(f"  ✓ Loaded checkpoint (epoch {checkpoint.get('epoch', '?') + 1})")
    else:
        print(f"  ⚠ No checkpoint found, using uninitialized model")

    model = model.to(device)

    # Run inference
    results = run_inference(args.video, model, device, config)

    print("\n  ✓ Inference complete!")


if __name__ == "__main__":
    main()
