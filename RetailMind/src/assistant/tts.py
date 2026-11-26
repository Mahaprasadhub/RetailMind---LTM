"""Optional VITS speech with standard-library PCM WAV export (no audio dependency)."""
from __future__ import annotations

import os
import wave
from pathlib import Path
from uuid import uuid4

import numpy as np

DEFAULT_TTS_MODEL = "facebook/mms-tts-eng"
DEFAULT_AUDIO_DIR = Path(__file__).resolve().parents[2] / "outputs" / "day17" / "audio"


def write_wav(path, audio, sample_rate):
    if type(sample_rate) is not int or not 8000 <= sample_rate <= 192000:
        raise ValueError("TTS sample rate must be an integer between 8000 and 192000 Hz.")
    samples = np.asarray(audio, dtype=np.float32)
    if samples.ndim == 2 and samples.shape[0] == 1:
        samples = samples[0]
    if samples.ndim != 1 or not samples.size or not np.isfinite(samples).all():
        raise ValueError("TTS must return a nonempty finite mono waveform.")
    if samples.size > sample_rate * 120:
        raise ValueError("TTS audio exceeds the 120-second reply limit.")
    pcm = (np.clip(samples, -1, 1) * 32767).astype("<i2")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp.wav")
    try:
        with wave.open(str(temporary), "wb") as handle:
            handle.setnchannels(1)
            handle.setsampwidth(2)
            handle.setframerate(sample_rate)
            handle.writeframes(pcm.tobytes())
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    return len(samples) / sample_rate


class TTSService:
    """English single-speaker MMS/VITS; integrated waveform decoder, no external vocoder."""
    def __init__(self, model_id=DEFAULT_TTS_MODEL, *, revision="main", device=None, local_files_only=False):
        self.model_id, self.revision = model_id, revision
        self.device, self.local_files_only = device, local_files_only
        self.model = self.tokenizer = None

    def load(self):
        if self.model is not None:
            return
        try:
            import torch
            from transformers import AutoTokenizer, VitsModel
            from src.multimodal.clip_encoder import resolve_device
            device = resolve_device(self.device)
            options = dict(revision=self.revision, local_files_only=self.local_files_only,
                           token=os.getenv("HF_TOKEN") or None)
            tokenizer = AutoTokenizer.from_pretrained(self.model_id, **options)
            model = VitsModel.from_pretrained(self.model_id, **options).to(device=device, dtype=torch.float32).eval()
            if model.config.num_speakers != 1:
                raise ValueError("Use a single-speaker VITS checkpoint; speaker selection is not configured.")
            self.model, self.tokenizer, self.device = model, tokenizer, device
        except Exception as exc:
            raise RuntimeError(f"Cannot load TTS '{self.model_id}'. Check Transformers, VITS checkpoint/cache and memory.") from exc

    def synthesize(self, text, *, output_dir=None, seed=42):
        if not isinstance(text, str) or not text.strip():
            raise ValueError("TTS requires nonempty reply text.")
        if len(text) > 1000:
            raise ValueError("Voice replies are limited to 1000 characters; the complete text reply is still available.")
        if type(seed) is not int or not 0 <= seed < 2**32:
            raise ValueError("TTS seed must be an integer from 0 to 2**32-1.")
        self.load()
        import torch
        inputs = self.tokenizer(text.strip(), return_tensors="pt")
        if inputs["input_ids"].numel() == 0:
            raise ValueError("The TTS tokenizer found no pronounceable text.")
        devices = [torch.cuda.current_device()] if self.device == "cuda" else []
        with torch.inference_mode(), torch.random.fork_rng(devices=devices):
            torch.manual_seed(seed)
            audio = self.model(**inputs.to(self.device)).waveform.detach().float().cpu().numpy()
        sample_rate = int(self.model.config.sampling_rate)
        path = Path(output_dir or DEFAULT_AUDIO_DIR).resolve() / f"reply_{uuid4().hex}.wav"
        duration = write_wav(path, audio, sample_rate)
        return {"audio_path": str(path), "sample_rate": sample_rate, "duration_seconds": duration,
                "model_id": self.model_id, "revision": self.revision,
                "resolved_revision": getattr(self.model.config, "_commit_hash", None),
                "device": self.device, "seed": seed, "format": "mono PCM16 WAV"}


def attach_voice(response, tts_service, output_dir=None):
    """Voice failure must not undo the stored text answer or conversation history."""
    try:
        response["voice"] = {"status": "ready", **tts_service.synthesize(response["answer"], output_dir=output_dir)}
    except Exception as exc:
        response["voice"] = {"status": "failed", "error": str(exc)}
    return response
