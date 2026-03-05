import librosa
import numpy as np


class TempoDetector:
    def __init__(self, sr: int = 22050):
        self.sr = sr

    def detect(self, file_path: str) -> float:
        y, sr = librosa.load(file_path, sr=self.sr, mono=True)
        tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
        if isinstance(tempo, np.ndarray):
            tempo = float(tempo[0])
        return round(float(tempo), 1)
