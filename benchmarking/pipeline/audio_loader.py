"""
Audio loading and chunking for benchmark inference.

Supports two modes:
  - Blind chunking (default): every sample goes through, no filtering.
  - VAD-filtered chunking (--vad): WebRTC VAD discards silence at the 30ms
    frame level, then the remaining voiced audio is chunked.

Both modes support an optional overlapping sliding window via overlap_pct.
"""

from __future__ import annotations

import os
import subprocess

import numpy as np
import soundfile as sf
import torch
from torch.utils.data import DataLoader, Dataset

from ..config import CHUNK_SAMPLES, TARGET_SR


def _decode_audio(path: str) -> tuple[np.ndarray, int]:
    """
    Try libsndfile (fast path) first; on failure, shell out to ffmpeg.
    ffmpeg handles ASVspoof DF codec-transcoded FLACs that libsndfile rejects.
    Returns mono float32 audio + sample rate.
    """
    try:
        audio, sr = sf.read(path, dtype="float32", always_2d=False)
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        return audio, sr
    except Exception:
        pass

    cmd = [
        "ffmpeg", "-v", "error", "-i", path,
        "-f", "f32le", "-ac", "1", "-ar", str(TARGET_SR), "-",
    ]
    proc = subprocess.run(cmd, capture_output=True, check=True)
    audio = np.frombuffer(proc.stdout, dtype=np.float32).copy()
    return audio, TARGET_SR

_VAD_FRAME_MS = 30  # WebRTC VAD requires 10, 20, or 30 ms frames
_BYTES_PER_SAMPLE = 2  # 16-bit PCM


# -------------------------- VAD ---------------------------
def _vad_filter(audio: np.ndarray, sr: int, vad_mode: int) -> np.ndarray:
    """
    Run WebRTC VAD on 30ms frames and return only the voiced samples
    as a contiguous float32 array. Silence frames are discarded entirely.
    """
    import webrtcvad

    vad = webrtcvad.Vad(vad_mode)

    # WebRTC VAD needs 16-bit PCM bytes
    pcm = (np.clip(audio, -1.0, 1.0) * 32767).astype(np.int16).tobytes()
    frame_bytes = int(sr * (_VAD_FRAME_MS / 1000.0)) * _BYTES_PER_SAMPLE
    frame_samples = int(sr * (_VAD_FRAME_MS / 1000.0))

    voiced_samples = []
    for offset in range(0, len(pcm) - frame_bytes + 1, frame_bytes):
        frame_pcm = pcm[offset : offset + frame_bytes]

        # If background noise, discard the entire frame; if speech, keep it.
        if vad.is_speech(frame_pcm, sr):
            sample_start = offset // _BYTES_PER_SAMPLE
            voiced_samples.append(audio[sample_start : sample_start + frame_samples])

    if not voiced_samples:
        return np.array([], dtype=np.float32)

    return np.concatenate(voiced_samples)


# ------------------------ CHUNKING ------------------------
def _chunk_audio(
    audio: np.ndarray, hop_samples: int, chunk_samples: int
) -> list[np.ndarray]:
    """
    Split audio into chunk_samples-sized windows advancing by hop_samples.
    The final chunk is zero-padded if shorter than chunk_samples.
    """
    if len(audio) == 0:
        return []

    chunks = []
    for start in range(0, max(len(audio) - chunk_samples + 1, 1), hop_samples):
        chunk = audio[start : start + chunk_samples]
        if len(chunk) < chunk_samples:
            chunk = np.pad(chunk, (0, chunk_samples - len(chunk)))
        chunks.append(chunk)

    return chunks


# -------------------- WORKER FUNCTION ---------------------
def _load_static(
    flac_path: str,
    use_vad: bool,
    vad_mode: int,
    normalize: bool = True,
) -> tuple[str, torch.Tensor | None]:
    """
    Loads the full audio file without any chunking.
    Returns (utt_id, 1D tensor of shape (full_samples,)) or (utt_id, None) on failure.
    """
    utt_id = os.path.splitext(os.path.basename(flac_path))[0]
    try:
        audio, sr = _decode_audio(flac_path)

        if sr != TARGET_SR:
            import scipy.signal as sps
            audio = sps.resample(audio, int(len(audio) * TARGET_SR / sr)).astype(np.float32)

        if len(audio) == 0:
            return utt_id, None

        if normalize:
            max_val = np.max(np.abs(audio))
            if max_val > 0:
                audio = audio / max_val

        if use_vad:
            audio = _vad_filter(audio, TARGET_SR, vad_mode)
            if len(audio) == 0:
                return utt_id, None

        return utt_id, torch.from_numpy(audio)
    except Exception as e:
        print(f"[WORKER ERROR] {utt_id}: {type(e).__name__}: {e}", flush=True)
        return utt_id, None


def _load_and_chunk(
    flac_path: str,
    use_vad: bool,
    vad_mode: int,
    hop_samples: int,
    chunk_samples: int,
    normalize: bool = True,
) -> tuple[str, torch.Tensor | None]:
    """
    Runs inside DataLoader worker processes.
    Returns (utt_id, chunks_tensor) where chunks_tensor is (N, CHUNK_SAMPLES),
    or (utt_id, None) on any failure.
    """
    utt_id = os.path.splitext(os.path.basename(flac_path))[0]
    try:
        audio, sr = _decode_audio(flac_path)

        # Force 16 kHz (ASVspoof files are already 16kHz — this is a safety net)
        if sr != TARGET_SR:
            import scipy.signal as sps

            audio = sps.resample(audio, int(len(audio) * TARGET_SR / sr)).astype(
                np.float32
            )

        if len(audio) == 0:
            return utt_id, None

        # Peak-normalise to [-1, 1] when requested by the model adapter
        if normalize:
            max_val = np.max(np.abs(audio))
            if max_val > 0:
                audio = audio / max_val

        # VAD: discard silence at 30ms frame level, keep only voiced audio
        if use_vad:
            audio = _vad_filter(audio, TARGET_SR, vad_mode)
            if len(audio) == 0:
                return utt_id, None

        # Chunk with sliding window (hop_samples == chunk_samples = no overlap)
        chunks = _chunk_audio(audio, hop_samples, chunk_samples)
        if not chunks:
            return utt_id, None

        return utt_id, torch.from_numpy(np.stack(chunks))
    except Exception as e:
        print(f"[WORKER ERROR] {utt_id}: {type(e).__name__}: {e}", flush=True)
        return utt_id, None


# ------------------ DATASET + DATALOADER ------------------
class UtteranceDataset(Dataset):
    """One item per FLAC file path; workers perform loading + chunking."""

    def __init__(
        self,
        flac_paths: list[str],
        use_vad: bool = False,
        vad_mode: int = 2,
        hop_samples: int = CHUNK_SAMPLES,
        chunk_samples: int = CHUNK_SAMPLES,
        normalize: bool = True,
        static: bool = False,
    ):
        self.paths = flac_paths
        self.use_vad = use_vad
        self.vad_mode = vad_mode
        self.hop_samples = hop_samples
        self.chunk_samples = chunk_samples
        self.normalize = normalize
        self.static = static

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int):
        if self.static:
            return _load_static(
                self.paths[idx],
                self.use_vad,
                self.vad_mode,
                self.normalize,
            )
        return _load_and_chunk(
            self.paths[idx],
            self.use_vad,
            self.vad_mode,
            self.hop_samples,
            self.chunk_samples,
            self.normalize,
        )


def _collate(batch):
    """Pass utterances through unchanged — chunk counts differ per file."""
    return batch


def build_loader(
    flac_paths: list[str],
    num_workers: int,
    use_vad: bool = False,
    vad_mode: int = 2,
    overlap_pct: int = 0,
    chunk_samples: int = CHUNK_SAMPLES,
    normalize: bool = True,
    static: bool = False,
) -> DataLoader:
    hop_samples = max(1, int(chunk_samples * (1 - overlap_pct / 100)))

    loader_kwargs = dict(
        batch_size=1,
        num_workers=num_workers,
        collate_fn=_collate,
        persistent_workers=num_workers > 0,
    )
    if num_workers > 0:
        loader_kwargs["prefetch_factor"] = 2

    return DataLoader(
        UtteranceDataset(flac_paths, use_vad, vad_mode, hop_samples, chunk_samples, normalize, static),
        **loader_kwargs,
    )
