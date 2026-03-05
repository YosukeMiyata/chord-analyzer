"""
ML-based chord detector using CQT features and ONNX Runtime.

Supports extended chord vocabulary including 7th, 9th, and slash chords.
Falls back to template matching if no ONNX model is available.
"""

import os
import numpy as np
import librosa
from pathlib import Path

try:
    import onnxruntime as ort

    HAS_ONNX = True
except ImportError:
    HAS_ONNX = False


NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

EXTENDED_CHORD_TYPES = {
    "maj": [1, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0],
    "min": [1, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0],
    "7": [1, 0, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0],
    "maj7": [1, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 1],
    "min7": [1, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 0],
    "dim": [1, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0, 0],
    "aug": [1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0],
    "sus4": [1, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 0],
    "sus2": [1, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0],
    "dim7": [1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0],
    "m7b5": [1, 0, 0, 1, 0, 0, 1, 0, 0, 0, 1, 0],
    "7sus4": [1, 0, 0, 0, 0, 1, 0, 1, 0, 0, 1, 0],
    "add9": [1, 0, 1, 0, 1, 0, 0, 1, 0, 0, 0, 0],
    "madd9": [1, 0, 1, 1, 0, 0, 0, 1, 0, 0, 0, 0],
    "9": [1, 0, 1, 0, 1, 0, 0, 1, 0, 0, 1, 0],
    "maj9": [1, 0, 1, 0, 1, 0, 0, 1, 0, 0, 0, 1],
    "min9": [1, 0, 1, 1, 0, 0, 0, 1, 0, 0, 1, 0],
    "6": [1, 0, 0, 0, 1, 0, 0, 1, 0, 1, 0, 0],
    "min6": [1, 0, 0, 1, 0, 0, 0, 1, 0, 1, 0, 0],
    "aug7": [1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 1, 0],
}


def _build_extended_labels_and_templates():
    labels = []
    templates = []
    for root_idx, root_name in enumerate(NOTE_NAMES):
        for chord_type, pattern in EXTENDED_CHORD_TYPES.items():
            rolled = np.roll(pattern, root_idx).astype(np.float64)
            templates.append(rolled)
            if chord_type == "maj":
                labels.append(root_name)
            elif chord_type == "min":
                labels.append(f"{root_name}m")
            else:
                labels.append(f"{root_name}{chord_type}")
    labels.append("N.C.")
    templates.append(np.zeros(12, dtype=np.float64))
    return labels, np.array(templates)


EXT_CHORD_LABELS, EXT_CHORD_TEMPLATES = _build_extended_labels_and_templates()
NUM_EXT_CHORDS = len(EXT_CHORD_LABELS)


def _extract_cqt_features(
    y: np.ndarray, sr: int, hop_length: int = 2048
) -> np.ndarray:
    cqt = librosa.cqt(y=y, sr=sr, hop_length=hop_length, n_bins=84, bins_per_octave=12)
    cqt_mag = np.abs(cqt)
    cqt_db = librosa.amplitude_to_db(cqt_mag, ref=np.max)
    return cqt_db


def _cqt_to_chroma(cqt_db: np.ndarray) -> np.ndarray:
    cqt_linear = librosa.db_to_amplitude(cqt_db)
    n_octaves = cqt_linear.shape[0] // 12
    chroma = np.zeros((12, cqt_linear.shape[1]))
    for octave in range(n_octaves):
        chroma += cqt_linear[octave * 12 : (octave + 1) * 12, :]
    norms = np.linalg.norm(chroma, axis=0, keepdims=True)
    norms[norms < 1e-6] = 1.0
    chroma /= norms
    return chroma


def _template_match_extended(chroma_vector: np.ndarray) -> tuple[int, float]:
    norm = np.linalg.norm(chroma_vector)
    if norm < 1e-6:
        return NUM_EXT_CHORDS - 1, 0.0

    chroma_normed = chroma_vector / norm
    best_idx = NUM_EXT_CHORDS - 1
    best_score = 0.0

    for i, template in enumerate(EXT_CHORD_TEMPLATES):
        t_norm = np.linalg.norm(template)
        if t_norm < 1e-6:
            continue
        score = float(np.dot(chroma_normed, template / t_norm))
        if score > best_score:
            best_score = score
            best_idx = i

    return best_idx, best_score


def _detect_bass_note(cqt_db: np.ndarray, frame_idx: int) -> int | None:
    low_bins = cqt_db[:24, frame_idx]
    peak_bin = int(np.argmax(low_bins))
    if low_bins[peak_bin] < -60:
        return None
    return peak_bin % 12


def _format_slash_chord(chord_label: str, bass_note_idx: int | None) -> str:
    if bass_note_idx is None or chord_label == "N.C.":
        return chord_label

    root_match = chord_label[:2] if len(chord_label) > 1 and chord_label[1] == "#" else chord_label[:1]
    root_idx = NOTE_NAMES.index(root_match) if root_match in NOTE_NAMES else -1

    if root_idx == bass_note_idx:
        return chord_label

    bass_name = NOTE_NAMES[bass_note_idx]
    return f"{chord_label}/{bass_name}"


def _viterbi_smooth(
    scores: np.ndarray, n_states: int, self_transition: float = 0.85
) -> np.ndarray:
    n_frames = scores.shape[0]
    if n_frames == 0:
        return np.array([], dtype=int)

    log_trans = np.full((n_states, n_states), np.log((1.0 - self_transition) / (n_states - 1)))
    np.fill_diagonal(log_trans, np.log(self_transition))

    log_start = np.full(n_states, np.log(1.0 / n_states))
    log_scores = np.log(np.clip(scores, 1e-10, None))

    viterbi = np.zeros((n_frames, n_states))
    backptr = np.zeros((n_frames, n_states), dtype=int)

    viterbi[0] = log_start + log_scores[0]

    for t in range(1, n_frames):
        trans_prob = viterbi[t - 1, :, np.newaxis] + log_trans
        backptr[t] = np.argmax(trans_prob, axis=0)
        viterbi[t] = np.max(trans_prob, axis=0) + log_scores[t]

    path = np.zeros(n_frames, dtype=int)
    path[-1] = np.argmax(viterbi[-1])
    for t in range(n_frames - 2, -1, -1):
        path[t] = backptr[t + 1, path[t + 1]]

    return path


def _merge_segments(
    chord_indices: np.ndarray, times: np.ndarray, labels: list[str]
) -> list[dict]:
    if len(chord_indices) == 0:
        return []

    segments = []
    current = chord_indices[0]
    start = times[0]

    for i in range(1, len(chord_indices)):
        if chord_indices[i] != current:
            segments.append(
                {
                    "start": round(float(start), 3),
                    "end": round(float(times[i]), 3),
                    "chord": labels[current],
                }
            )
            current = chord_indices[i]
            start = times[i]

    last_dur = (times[-1] - times[-2]) if len(times) > 1 else 0.5
    segments.append(
        {
            "start": round(float(start), 3),
            "end": round(float(times[-1] + last_dur), 3),
            "chord": labels[current],
        }
    )

    return segments


class MLChordDetector:
    def __init__(
        self,
        model_path: str | None = None,
        hop_length: int = 2048,
        sr: int = 22050,
        use_slash_chords: bool = True,
    ):
        self.hop_length = hop_length
        self.sr = sr
        self.use_slash_chords = use_slash_chords
        self.session = None

        if model_path is None:
            default_path = Path(__file__).parent.parent / "models" / "chord_model.onnx"
            if default_path.exists():
                model_path = str(default_path)

        if model_path and HAS_ONNX and os.path.exists(model_path):
            self.session = ort.InferenceSession(
                model_path, providers=["CPUExecutionProvider"]
            )

    def detect(self, file_path: str) -> list[dict]:
        y, sr = librosa.load(file_path, sr=self.sr, mono=True)

        cqt_db = _extract_cqt_features(y, sr, self.hop_length)
        chroma = _cqt_to_chroma(cqt_db)

        n_frames = chroma.shape[1]
        times = librosa.frames_to_time(
            np.arange(n_frames), sr=sr, hop_length=self.hop_length
        )

        if self.session is not None:
            chord_indices = self._predict_with_model(chroma)
        else:
            chord_indices, scores = self._predict_with_templates(chroma)
            chord_indices = _viterbi_smooth(scores, NUM_EXT_CHORDS)

        labels = list(EXT_CHORD_LABELS)

        if self.use_slash_chords:
            final_labels = []
            for i, idx in enumerate(chord_indices):
                bass = _detect_bass_note(cqt_db, min(i, cqt_db.shape[1] - 1))
                final_labels.append(_format_slash_chord(labels[idx], bass))
            segments = _merge_segments_with_labels(chord_indices, times, final_labels)
        else:
            segments = _merge_segments(chord_indices, times, labels)

        return [
            seg for seg in segments
            if seg["chord"] != "N.C." or (seg["end"] - seg["start"]) > 0.5
        ]

    def _predict_with_model(self, chroma: np.ndarray) -> np.ndarray:
        input_name = self.session.get_inputs()[0].name
        input_data = chroma.T.astype(np.float32)
        if len(input_data.shape) == 2:
            input_data = input_data[np.newaxis, :]
        outputs = self.session.run(None, {input_name: input_data})
        predictions = outputs[0]
        if len(predictions.shape) == 3:
            predictions = predictions[0]
        return np.argmax(predictions, axis=-1)

    def _predict_with_templates(
        self, chroma: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        n_frames = chroma.shape[1]
        indices = np.zeros(n_frames, dtype=int)
        scores_matrix = np.zeros((n_frames, NUM_EXT_CHORDS))

        for i in range(n_frames):
            idx, score = _template_match_extended(chroma[:, i])
            indices[i] = idx
            for j, template in enumerate(EXT_CHORD_TEMPLATES):
                t_norm = np.linalg.norm(template)
                c_norm = np.linalg.norm(chroma[:, i])
                if t_norm > 1e-6 and c_norm > 1e-6:
                    scores_matrix[i, j] = max(
                        0.0,
                        float(np.dot(chroma[:, i] / c_norm, template / t_norm)),
                    )

        return indices, scores_matrix

    def get_duration(self, file_path: str) -> float:
        return round(float(librosa.get_duration(filename=file_path)), 3)


def _merge_segments_with_labels(
    chord_indices: np.ndarray, times: np.ndarray, per_frame_labels: list[str]
) -> list[dict]:
    if len(chord_indices) == 0:
        return []

    segments = []
    current_label = per_frame_labels[0]
    start = times[0]

    for i in range(1, len(chord_indices)):
        if per_frame_labels[i] != current_label:
            segments.append(
                {
                    "start": round(float(start), 3),
                    "end": round(float(times[i]), 3),
                    "chord": current_label,
                }
            )
            current_label = per_frame_labels[i]
            start = times[i]

    last_dur = (times[-1] - times[-2]) if len(times) > 1 else 0.5
    segments.append(
        {
            "start": round(float(start), 3),
            "end": round(float(times[-1] + last_dur), 3),
            "chord": current_label,
        }
    )

    return segments
