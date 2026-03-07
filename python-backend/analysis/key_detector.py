import numpy as np
import librosa

NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

MAJOR_PROFILE = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
MINOR_PROFILE = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])


class KeyDetector:
    """Krumhansl-Schmuckler key-finding algorithm with tuning correction."""

    def __init__(self, sr: int = 22050):
        self.sr = sr

    def detect(self, file_path: str) -> dict:
        y, sr = librosa.load(file_path, sr=self.sr, mono=True)

        tuning = librosa.estimate_tuning(y=y, sr=sr)
        chroma = librosa.feature.chroma_cqt(y=y, sr=sr, tuning=tuning)
        chroma_avg = np.mean(chroma, axis=1)

        best_corr = -2.0
        best_key = 0
        best_mode = "major"

        for shift in range(12):
            major_shifted = np.roll(MAJOR_PROFILE, shift)
            minor_shifted = np.roll(MINOR_PROFILE, shift)

            corr_major = np.corrcoef(chroma_avg, major_shifted)[0, 1]
            corr_minor = np.corrcoef(chroma_avg, minor_shifted)[0, 1]

            if corr_major > best_corr:
                best_corr = corr_major
                best_key = shift
                best_mode = "major"

            if corr_minor > best_corr:
                best_corr = corr_minor
                best_key = shift
                best_mode = "minor"

        return {
            "key": NOTE_NAMES[best_key],
            "mode": best_mode,
        }
