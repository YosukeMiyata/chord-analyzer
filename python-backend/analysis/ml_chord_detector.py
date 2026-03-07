"""
Two-phase chord detection with tuning correction and beat-synchronized
template matching.

Phase 1 — Root + quality (major/minor, 25 states):
  Per-beat argmax with mode-filter smoothing.  Viterbi is intentionally
  avoided because cosine-similarity scores on real audio are too flat
  (typical gap between 1st and 2nd place < 0.02) for any self-transition
  probability to work correctly.

Phase 2 — Quality refinement:
  Upgrade triads to 7th / dim / aug / sus / 7sus4 where chroma evidence
  is strong.

Phase 3 — Optional slash-chord annotation from low-frequency chroma.

Supports custom A4 tuning (e.g. 432 Hz) for artists who deviate from 440 Hz.
"""

import logging
import numpy as np
import librosa

logger = logging.getLogger(__name__)

NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

_MAJ = [1, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0]
_MIN = [1, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0]

QUALITY_TEMPLATES = {
    "7":     [1, 0, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0],
    "maj7":  [1, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 1],
    "m7":    [1, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 0],
    "dim":   [1, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0, 0],
    "aug":   [1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0],
    "sus4":  [1, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 0],
    "7sus4": [1, 0, 0, 0, 0, 1, 0, 1, 0, 0, 1, 0],
    "m7b5":  [1, 0, 0, 1, 0, 0, 1, 0, 0, 0, 1, 0],
}

UPGRADE_FROM_MAJ = ["7", "maj7", "sus4", "aug", "7sus4"]
UPGRADE_FROM_MIN = ["m7", "dim", "7sus4", "m7b5"]


def _build_phase1_templates() -> tuple[list[str], np.ndarray]:
    """24 templates (12 major + 12 minor) + N.C."""
    labels: list[str] = []
    templates: list[np.ndarray] = []
    for root in range(12):
        t = np.roll(_MAJ, root).astype(np.float64)
        t /= np.linalg.norm(t)
        templates.append(t)
        labels.append(NOTE_NAMES[root])
    for root in range(12):
        t = np.roll(_MIN, root).astype(np.float64)
        t /= np.linalg.norm(t)
        templates.append(t)
        labels.append(f"{NOTE_NAMES[root]}m")
    labels.append("N.C.")
    templates.append(np.zeros(12, dtype=np.float64))
    return labels, np.array(templates)


P1_LABELS, P1_TEMPLATES = _build_phase1_templates()
N_P1 = len(P1_LABELS)


def _l2_normalize_columns(m: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(m, axis=0, keepdims=True)
    norms = np.where(norms < 1e-8, 1.0, norms)
    return m / norms


def _cosine_scores(chroma: np.ndarray, templates: np.ndarray) -> np.ndarray:
    cn = _l2_normalize_columns(chroma)
    return (templates @ cn).T


def _balanced_scores(chroma: np.ndarray, alpha: float = 1.5) -> np.ndarray:
    """Score templates by chord-tone energy minus non-chord-tone penalty.

    More discriminative than cosine similarity for major/minor because
    energy at non-chord positions actively hurts the score.
    """
    cn = _l2_normalize_columns(chroma)
    n_beats = cn.shape[1]

    raw_patterns: list[np.ndarray] = []
    for root in range(12):
        raw_patterns.append(np.array(np.roll(_MAJ, root), dtype=np.float64))
    for root in range(12):
        raw_patterns.append(np.array(np.roll(_MIN, root), dtype=np.float64))
    raw_patterns.append(np.zeros(12, dtype=np.float64))

    n_templates = len(raw_patterns)
    scores = np.zeros((n_beats, n_templates))

    for j in range(n_templates):
        on_mask = raw_patterns[j] > 0
        n_on = int(on_mask.sum())
        if n_on == 0:
            scores[:, j] = -0.05
            continue
        off_mask = ~on_mask
        on_energy = cn[on_mask].mean(axis=0)
        off_energy = cn[off_mask].mean(axis=0)
        scores[:, j] = on_energy - alpha * off_energy

    return scores


def _argmax_and_smooth(scores: np.ndarray, window: int = 3) -> np.ndarray:
    """Pick best chord per beat, then apply mode filter to remove noise."""
    n = scores.shape[0]
    if n == 0:
        return np.array([], dtype=int)

    raw = np.argmax(scores, axis=1)

    if n <= 2:
        return raw

    smoothed = raw.copy()
    half = window // 2
    for i in range(n):
        start = max(0, i - half)
        end = min(n, i + half + 1)
        segment = raw[start:end]
        values, counts = np.unique(segment, return_counts=True)
        smoothed[i] = values[np.argmax(counts)]

    return smoothed


def _merge_short_segments(
    indices: np.ndarray, scores: np.ndarray, min_beats: int = 2
) -> np.ndarray:
    """Absorb segments shorter than min_beats into the best-scoring neighbor."""
    n = len(indices)
    if n < 3:
        return indices

    result = indices.copy()

    segments: list[tuple[int, int, int]] = []
    current = result[0]
    seg_start = 0
    for i in range(1, n):
        if result[i] != current:
            segments.append((seg_start, i, current))
            current = result[i]
            seg_start = i
    segments.append((seg_start, n, current))

    for start, end, _chord in segments:
        length = end - start
        if length >= min_beats:
            continue

        left_chord = result[start - 1] if start > 0 else -1
        right_chord = result[end] if end < n else -1

        if left_chord >= 0 and right_chord >= 0:
            left_score = float(scores[start:end, left_chord].mean())
            right_score = float(scores[start:end, right_chord].mean())
            replacement = left_chord if left_score >= right_score else right_chord
        elif left_chord >= 0:
            replacement = left_chord
        elif right_chord >= 0:
            replacement = right_chord
        else:
            continue

        result[start:end] = replacement

    return result


def _try_upgrade(chroma_vec: np.ndarray, label: str) -> str:
    if label == "N.C.":
        return label

    root_str = label[:2] if len(label) > 1 and label[1] == "#" else label[:1]
    root_idx = NOTE_NAMES.index(root_str) if root_str in NOTE_NAMES else -1
    if root_idx < 0:
        return label

    is_minor = label.endswith("m")
    candidates = UPGRADE_FROM_MIN if is_minor else UPGRADE_FROM_MAJ

    norm = np.linalg.norm(chroma_vec)
    if norm < 1e-8:
        return label
    cn = chroma_vec / norm

    base_pattern = np.roll(_MIN if is_minor else _MAJ, root_idx).astype(np.float64)
    base_pattern /= np.linalg.norm(base_pattern)
    base_score = float(np.dot(cn, base_pattern))

    threshold = 0.10
    best_label = label
    best_score = base_score

    for q_type in candidates:
        tmpl = np.roll(QUALITY_TEMPLATES[q_type], root_idx).astype(np.float64)
        tn = np.linalg.norm(tmpl)
        if tn > 0:
            tmpl /= tn
        score = float(np.dot(cn, tmpl))
        if score > best_score + threshold:
            best_score = score
            best_label = f"{root_str}{q_type}"

    return best_label


def _detect_bass(chroma_low: np.ndarray, chord_label: str) -> str:
    if chord_label == "N.C.":
        return chord_label

    root_str = chord_label[:2] if len(chord_label) > 1 and chord_label[1] == "#" else chord_label[:1]
    root_idx = NOTE_NAMES.index(root_str) if root_str in NOTE_NAMES else -1
    if root_idx < 0:
        return chord_label

    sorted_vals = np.sort(chroma_low)[::-1]
    peak = int(np.argmax(chroma_low))

    if sorted_vals[0] < sorted_vals[1] * 2.0:
        return chord_label
    if peak == root_idx:
        return chord_label

    return f"{chord_label}/{NOTE_NAMES[peak]}"


def _merge_segments(labels: list[str], times: np.ndarray) -> list[dict]:
    if not labels:
        return []
    segments: list[dict] = []
    current = labels[0]
    start = times[0]
    for i in range(1, len(labels)):
        if labels[i] != current:
            segments.append({
                "start": round(float(start), 3),
                "end": round(float(times[i]), 3),
                "chord": current,
            })
            current = labels[i]
            start = times[i]
    last_dur = float(times[-1] - times[-2]) if len(times) > 1 else 0.5
    segments.append({
        "start": round(float(start), 3),
        "end": round(float(times[-1] + last_dur), 3),
        "chord": current,
    })
    return segments


def _a4_to_tuning_offset(a4_freq: float) -> float:
    return 12.0 * np.log2(a4_freq / 440.0)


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

    def detect(self, file_path: str, a4_freq: float | None = None) -> list[dict]:
        y, sr = librosa.load(file_path, sr=self.sr, mono=True)

        y_harmonic = librosa.effects.harmonic(y, margin=2.0)

        if a4_freq is not None:
            tuning = _a4_to_tuning_offset(a4_freq)
            logger.info("Using A4=%.1f Hz → tuning: %.3f st", a4_freq, tuning)
        else:
            tuning = librosa.estimate_tuning(y=y_harmonic, sr=sr)
            logger.info("Auto-detected tuning: %.3f st", tuning)

        chroma = librosa.feature.chroma_cqt(
            y=y_harmonic,
            sr=sr,
            hop_length=self.hop_length,
            tuning=tuning,
            n_chroma=12,
            fmin=librosa.note_to_hz("C2"),
            n_octaves=6,
        )

        _tempo, beat_frames = librosa.beat.beat_track(
            y=y, sr=sr, hop_length=self.hop_length, units="frames"
        )

        n_cframes = chroma.shape[1]

        if len(beat_frames) < 2:
            duration = len(y) / sr
            beat_times = np.arange(0, duration, 0.5)
            bf = librosa.time_to_frames(
                beat_times, sr=sr, hop_length=self.hop_length
            )
            bf = np.clip(bf, 0, n_cframes - 1)
            beat_chroma = chroma[:, bf]
        else:
            bf = np.clip(beat_frames, 0, n_cframes - 1)
            beat_chroma = librosa.util.sync(
                chroma, bf, aggregate=np.median
            )
            beat_times = librosa.frames_to_time(
                bf, sr=sr, hop_length=self.hop_length
            )

        n_beats = beat_chroma.shape[1]
        if len(beat_times) > n_beats:
            beat_times = beat_times[:n_beats]
        elif n_beats > len(beat_times):
            beat_chroma = beat_chroma[:, :len(beat_times)]
            n_beats = len(beat_times)

        raw_mean = beat_chroma.mean(axis=1)
        raw_mean_norm = raw_mean / (raw_mean.sum() + 1e-8)
        logger.info(
            "Chroma: %s",
            {NOTE_NAMES[i]: round(float(raw_mean_norm[i]), 3) for i in range(12)},
        )

        scores = _balanced_scores(beat_chroma, alpha=0.8)

        if n_beats > 0:
            sample_indices = [0, n_beats // 4, n_beats // 2, 3 * n_beats // 4]
            for si in sample_indices:
                if si < n_beats:
                    top3 = np.argsort(scores[si])[::-1][:3]
                    top3_info = [(P1_LABELS[t], round(float(scores[si, t]), 3)) for t in top3]
                    logger.info("Beat %d top-3: %s", si, top3_info)

        chord_indices = _argmax_and_smooth(scores, window=5)
        chord_indices = _merge_short_segments(chord_indices, scores, min_beats=3)

        if self.use_slash_chords:
            chroma_low = librosa.feature.chroma_cqt(
                y=y_harmonic,
                sr=sr,
                hop_length=self.hop_length,
                tuning=tuning,
                n_chroma=12,
                fmin=librosa.note_to_hz("C2"),
                n_octaves=2,
            )
            if len(beat_frames) >= 2:
                beat_chroma_low = librosa.util.sync(
                    chroma_low,
                    np.clip(beat_frames, 0, chroma_low.shape[1] - 1),
                    aggregate=np.median,
                )
            else:
                beat_chroma_low = chroma_low[:, bf]
            if beat_chroma_low.shape[1] > n_beats:
                beat_chroma_low = beat_chroma_low[:, :n_beats]

        final_labels: list[str] = []
        for i, idx in enumerate(chord_indices):
            label = P1_LABELS[idx]
            label = _try_upgrade(beat_chroma[:, i], label)

            if self.use_slash_chords and i < beat_chroma_low.shape[1]:
                label = _detect_bass(beat_chroma_low[:, i], label)

            final_labels.append(label)

        segments = _merge_segments(final_labels, beat_times)

        unique_chords = set(seg["chord"] for seg in segments)
        logger.info("Chord variety: %d unique in %d segments", len(unique_chords), len(segments))

        progression_preview = [seg["chord"] for seg in segments[:30]]
        logger.info("Progression (first 30): %s", " | ".join(progression_preview))

        return [
            seg for seg in segments
            if seg["chord"] != "N.C." or (seg["end"] - seg["start"]) > 0.5
        ]

    def get_duration(self, file_path: str) -> float:
        return round(float(librosa.get_duration(path=file_path)), 3)
