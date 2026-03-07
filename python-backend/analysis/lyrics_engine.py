"""
Lyrics transcription engine using faster-whisper (CTranslate2-based Whisper).

Provides word-level timestamps for synchronization with chord display.
Supports multiple languages including English and Japanese.
"""

import logging

logger = logging.getLogger(__name__)

try:
    from faster_whisper import WhisperModel

    HAS_WHISPER = True
except ImportError:
    HAS_WHISPER = False


class LyricsEngine:
    def __init__(self, model_size: str = "medium", device: str = "cpu", compute_type: str = "int8"):
        self.model_size = model_size
        self.device = device
        self.compute_type = compute_type
        self.model = None
        self._loaded = False

    def _ensure_loaded(self):
        if self._loaded:
            return
        if not HAS_WHISPER:
            raise RuntimeError("faster-whisper is not installed")
        logger.info("Loading Whisper model '%s' (device=%s, compute=%s)...",
                     self.model_size, self.device, self.compute_type)
        self.model = WhisperModel(
            self.model_size,
            device=self.device,
            compute_type=self.compute_type,
        )
        self._loaded = True
        logger.info("Whisper model loaded successfully")

    def transcribe(self, file_path: str, language: str | None = None) -> dict:
        self._ensure_loaded()

        logger.info("Transcribing: %s (language=%s)", file_path, language or "auto")

        segments_gen, info = self.model.transcribe(
            file_path,
            language=language,
            word_timestamps=True,
            vad_filter=False,
        )

        segments = []
        words = []

        for segment in segments_gen:
            text = segment.text.strip()
            if not text:
                continue
            segments.append({
                "start": round(segment.start, 3),
                "end": round(segment.end, 3),
                "text": text,
            })

            if segment.words:
                for word in segment.words:
                    w = word.word.strip()
                    if w:
                        words.append({
                            "start": round(word.start, 3),
                            "end": round(word.end, 3),
                            "word": w,
                        })

        logger.info("Transcription complete: %d segments, %d words, language=%s (%.1f%%)",
                     len(segments), len(words), info.language, info.language_probability * 100)

        return {
            "language": info.language,
            "language_probability": round(info.language_probability, 3),
            "segments": segments,
            "words": words,
        }

    @property
    def available(self) -> bool:
        return HAS_WHISPER
