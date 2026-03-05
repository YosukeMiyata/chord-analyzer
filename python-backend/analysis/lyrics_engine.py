"""
Lyrics transcription engine using faster-whisper (CTranslate2-based Whisper).

Provides word-level timestamps for synchronization with chord display.
"""

try:
    from faster_whisper import WhisperModel

    HAS_WHISPER = True
except ImportError:
    HAS_WHISPER = False


class LyricsSegment:
    def __init__(self, start: float, end: float, text: str):
        self.start = round(start, 3)
        self.end = round(end, 3)
        self.text = text.strip()


class LyricsWord:
    def __init__(self, start: float, end: float, word: str):
        self.start = round(start, 3)
        self.end = round(end, 3)
        self.word = word.strip()


class LyricsEngine:
    def __init__(self, model_size: str = "base", device: str = "auto", compute_type: str = "int8"):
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
        self.model = WhisperModel(
            self.model_size,
            device=self.device,
            compute_type=self.compute_type,
        )
        self._loaded = True

    def transcribe(self, file_path: str, language: str | None = None) -> dict:
        self._ensure_loaded()

        segments_gen, info = self.model.transcribe(
            file_path,
            language=language,
            word_timestamps=True,
            vad_filter=True,
        )

        segments = []
        words = []

        for segment in segments_gen:
            segments.append({
                "start": round(segment.start, 3),
                "end": round(segment.end, 3),
                "text": segment.text.strip(),
            })

            if segment.words:
                for word in segment.words:
                    words.append({
                        "start": round(word.start, 3),
                        "end": round(word.end, 3),
                        "word": word.word.strip(),
                    })

        return {
            "language": info.language,
            "language_probability": round(info.language_probability, 3),
            "segments": segments,
            "words": words,
        }

    @property
    def available(self) -> bool:
        return HAS_WHISPER
