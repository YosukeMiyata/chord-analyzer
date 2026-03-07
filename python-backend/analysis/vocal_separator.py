"""
Vocal and instrument separation using demucs.

Separates audio into stems (vocals, drums, bass, other) to improve
chord detection accuracy by isolating harmonic content.
"""

import os
import logging
import tempfile
import numpy as np
import soundfile as sf

logger = logging.getLogger(__name__)

try:
    import torch
    import torchaudio
    from demucs_infer.pretrained import get_model
    from demucs_infer.apply import apply_model

    HAS_DEMUCS = True
except ImportError:
    try:
        import torch
        import torchaudio
        from demucs.pretrained import get_model
        from demucs.apply import apply_model

        HAS_DEMUCS = True
    except ImportError:
        HAS_DEMUCS = False


class VocalSeparator:
    def __init__(self, model_name: str = "htdemucs"):
        self.model = None
        self.model_name = model_name
        self._loaded = False

    def _ensure_loaded(self):
        if self._loaded:
            return
        if not HAS_DEMUCS:
            raise RuntimeError("demucs is not installed")
        logger.info("Loading demucs model '%s'...", self.model_name)
        self.model = get_model(self.model_name)
        self.model.eval()
        if torch.cuda.is_available():
            self.model.cuda()
        self._loaded = True
        logger.info("Demucs model loaded successfully")

    def _load_audio(self, file_path: str):
        """Load audio with fallback from torchaudio to soundfile+librosa."""
        try:
            waveform, sr = torchaudio.load(file_path)
            return waveform, sr
        except (ImportError, RuntimeError, Exception) as e:
            logger.warning("torchaudio.load failed (%s), trying soundfile fallback", e)
            import librosa
            y, sr = librosa.load(file_path, sr=self.model.samplerate, mono=False)
            waveform = torch.from_numpy(y)
            if waveform.dim() == 1:
                waveform = waveform.unsqueeze(0)
            return waveform, sr

    def separate(self, file_path: str) -> dict[str, np.ndarray]:
        self._ensure_loaded()

        waveform, sr = self._load_audio(file_path)

        if sr != self.model.samplerate:
            resampler = torchaudio.transforms.Resample(sr, self.model.samplerate)
            waveform = resampler(waveform)

        if waveform.dim() == 1:
            waveform = waveform.unsqueeze(0)
        if waveform.shape[0] == 1:
            waveform = waveform.repeat(2, 1)

        ref = waveform.mean(0)
        waveform = (waveform - ref.mean()) / ref.std()

        device = next(self.model.parameters()).device
        sources = apply_model(
            self.model,
            waveform.unsqueeze(0).to(device),
            shifts=1,
            split=True,
            overlap=0.25,
        )

        sources = sources * ref.std() + ref.mean()
        sources = sources.squeeze(0).cpu().numpy()

        source_names = self.model.sources
        result = {}
        for i, name in enumerate(source_names):
            result[name] = sources[i]

        return result

    def get_accompaniment(self, file_path: str, output_path: str | None = None) -> str:
        """Remove vocals and return path to accompaniment audio."""
        stems = self.separate(file_path)

        accompaniment = np.zeros_like(stems.get("drums", np.zeros(1)))
        for name, audio in stems.items():
            if name != "vocals":
                accompaniment = accompaniment + audio if accompaniment.shape == audio.shape else audio

        if output_path is None:
            fd, output_path = tempfile.mkstemp(suffix=".wav")
            os.close(fd)

        if accompaniment.ndim == 1:
            accompaniment = accompaniment[np.newaxis, :]

        sf.write(output_path, accompaniment.T, self.model.samplerate)
        logger.info("Accompaniment saved to %s", output_path)
        return output_path

    def get_bass(self, file_path: str, output_path: str | None = None) -> str:
        """Extract bass stem and return path to bass audio."""
        stems = self.separate(file_path)
        bass = stems.get("bass", None)

        if bass is None:
            raise ValueError("No bass stem found in separation result")

        if output_path is None:
            fd, output_path = tempfile.mkstemp(suffix=".wav")
            os.close(fd)

        if bass.ndim == 1:
            bass = bass[np.newaxis, :]

        sf.write(output_path, bass.T, self.model.samplerate)
        return output_path

    @property
    def available(self) -> bool:
        return HAS_DEMUCS
