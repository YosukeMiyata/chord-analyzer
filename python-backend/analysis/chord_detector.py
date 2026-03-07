import numpy as np
import librosa
from hmmlearn import hmm

NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

CHORD_TYPES = {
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
}


def _build_chord_templates() -> tuple[list[str], np.ndarray]:
    labels = []
    templates = []
    for root_idx, root_name in enumerate(NOTE_NAMES):
        for chord_type, pattern in CHORD_TYPES.items():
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


CHORD_LABELS, CHORD_TEMPLATES = _build_chord_templates()
NUM_CHORDS = len(CHORD_LABELS)


def _match_chroma_to_chord(chroma_vector: np.ndarray) -> int:
    """Match using presence/absence scoring to avoid bias toward complex chords."""
    norm = np.linalg.norm(chroma_vector)
    if norm < 1e-6:
        return NUM_CHORDS - 1

    chroma_normed = chroma_vector / norm
    best_idx = NUM_CHORDS - 1
    best_score = 0.0

    for i, template in enumerate(CHORD_TEMPLATES):
        t_norm = np.linalg.norm(template)
        if t_norm < 1e-6:
            continue

        on_mask = template > 0
        off_mask = ~on_mask
        on_energy = chroma_normed[on_mask].mean() if on_mask.any() else 0.0
        off_energy = chroma_normed[off_mask].mean() if off_mask.any() else 0.0
        score = on_energy - off_energy * 0.5

        if score > best_score:
            best_score = score
            best_idx = i

    if best_score < 0.05:
        return NUM_CHORDS - 1
    return best_idx


def _smooth_with_hmm(chord_indices: np.ndarray) -> np.ndarray:
    n_states = NUM_CHORDS
    n_samples = len(chord_indices)

    if n_samples < 3:
        return chord_indices

    observations = chord_indices.reshape(-1, 1).astype(np.float64)
    observations += np.random.normal(0, 0.01, observations.shape)

    try:
        model = hmm.GaussianHMM(
            n_components=n_states,
            covariance_type="diag",
            n_iter=50,
            random_state=42,
        )

        startprob = np.ones(n_states) / n_states
        model.startprob_ = startprob

        self_transition = 0.8
        other_transition = (1.0 - self_transition) / (n_states - 1)
        transmat = np.full((n_states, n_states), other_transition)
        np.fill_diagonal(transmat, self_transition)
        model.transmat_ = transmat

        means = np.arange(n_states).reshape(-1, 1).astype(np.float64)
        model.means_ = means
        model.covars_ = np.ones((n_states, 1)) * 0.5

        smoothed = model.predict(observations)
        return smoothed
    except Exception:
        return _simple_smooth(chord_indices)


def _simple_smooth(chord_indices: np.ndarray, window: int = 3) -> np.ndarray:
    smoothed = chord_indices.copy()
    for i in range(1, len(chord_indices) - 1):
        window_start = max(0, i - window // 2)
        window_end = min(len(chord_indices), i + window // 2 + 1)
        segment = chord_indices[window_start:window_end]
        values, counts = np.unique(segment, return_counts=True)
        smoothed[i] = values[np.argmax(counts)]
    return smoothed


def _merge_consecutive(
    chord_indices: np.ndarray, times: np.ndarray
) -> list[dict]:
    if len(chord_indices) == 0:
        return []

    segments = []
    current_chord = chord_indices[0]
    start_time = times[0]

    for i in range(1, len(chord_indices)):
        if chord_indices[i] != current_chord:
            segments.append(
                {
                    "start": round(float(start_time), 3),
                    "end": round(float(times[i]), 3),
                    "chord": CHORD_LABELS[current_chord],
                }
            )
            current_chord = chord_indices[i]
            start_time = times[i]

    segments.append(
        {
            "start": round(float(start_time), 3),
            "end": round(float(times[-1] + (times[-1] - times[-2]) if len(times) > 1 else times[-1] + 0.5), 3),
            "chord": CHORD_LABELS[current_chord],
        }
    )

    return segments


def _get_beat_times(y: np.ndarray, sr: int) -> np.ndarray:
    """Detect beat positions and return their times in seconds."""
    tempo, beat_frames = librosa.beat.beat_track(y=y, sr=sr, units="frames")
    if len(beat_frames) < 2:
        duration = len(y) / sr
        beat_times = np.arange(0, duration, 0.5)
        return beat_times
    beat_times = librosa.frames_to_time(beat_frames, sr=sr)
    return beat_times


def _sync_chroma_to_beats(
    chroma: np.ndarray, beat_frames: np.ndarray
) -> np.ndarray:
    """Aggregate chroma features to beat boundaries using median."""
    beat_chroma = librosa.util.sync(chroma, beat_frames, aggregate=np.median)
    return beat_chroma


class ChordDetector:
    def __init__(self, hop_length: int = 2048, sr: int = 22050):
        self.hop_length = hop_length
        self.sr = sr

    def detect(self, file_path: str) -> list[dict]:
        y, sr = librosa.load(file_path, sr=self.sr, mono=True)

        chroma = librosa.feature.chroma_cqt(
            y=y, sr=sr, hop_length=self.hop_length, n_chroma=12
        )

        _tempo, beat_frames = librosa.beat.beat_track(
            y=y, sr=sr, hop_length=self.hop_length, units="frames"
        )

        if len(beat_frames) < 2:
            n_frames = chroma.shape[1]
            duration = len(y) / sr
            beat_times = np.arange(0, duration, 0.5)
            frame_indices = librosa.time_to_frames(
                beat_times, sr=sr, hop_length=self.hop_length
            )
            frame_indices = np.clip(frame_indices, 0, n_frames - 1)
            beat_chroma = chroma[:, frame_indices]
        else:
            beat_chroma = _sync_chroma_to_beats(chroma, beat_frames)
            beat_times = librosa.frames_to_time(
                beat_frames, sr=sr, hop_length=self.hop_length
            )

        if beat_chroma.shape[1] > len(beat_times):
            beat_chroma = beat_chroma[:, :len(beat_times)]
        elif len(beat_times) > beat_chroma.shape[1]:
            beat_times = beat_times[:beat_chroma.shape[1]]

        n_beats = beat_chroma.shape[1]
        chord_indices = np.array(
            [_match_chroma_to_chord(beat_chroma[:, i]) for i in range(n_beats)]
        )

        smoothed = _smooth_with_hmm(chord_indices)
        segments = _merge_consecutive(smoothed, beat_times)

        return [seg for seg in segments if seg["chord"] != "N.C." or (seg["end"] - seg["start"]) > 0.5]

    def get_duration(self, file_path: str) -> float:
        duration = librosa.get_duration(path=file_path)
        return round(float(duration), 3)
