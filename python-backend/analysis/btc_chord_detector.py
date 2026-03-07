"""
Chord detector using the pre-trained BTC (Bi-directional Transformer for
Chord Recognition) model.

Post-processing pipeline:
  1. BTC frame-level predictions (~0.09s resolution)
  2. Quantize to beats via majority vote
  3. Group beats into measures (max 4 chords per measure)
  4. Eliminate N.C. by inheriting from neighbors
  5. Optional: chroma-based slash chord / 9th detection
"""

import logging
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import librosa

logger = logging.getLogger(__name__)

_BTC_DIR = Path(__file__).resolve().parent.parent / "models" / "btc"
_WEIGHTS_PATH = _BTC_DIR / "btc_model_large_voca.pt"
_CONFIG_PATH = _BTC_DIR / "run_config.yaml"

_CHORD_LABEL_MAP = {
    ":min": "m",
    ":maj": "",
    ":dim": "dim",
    ":aug": "aug",
    ":min6": "m6",
    ":maj6": "6",
    ":min7": "m7",
    ":minmaj7": "mM7",
    ":maj7": "M7",
    ":7": "7",
    ":dim7": "dim7",
    ":hdim7": "m7b5",
    ":sus2": "sus2",
    ":sus4": "sus4",
}

NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def _btc_label_to_display(label: str) -> str:
    if label in ("N", "X"):
        return "N.C."
    for suffix, replacement in _CHORD_LABEL_MAP.items():
        if label.endswith(suffix):
            root = label[: -len(suffix)]
            return root + replacement
    return label


def _a4_to_tuning_offset(a4_freq: float) -> float:
    return 12.0 * np.log2(a4_freq / 440.0)


def _parse_chord_root(chord: str) -> int:
    """Return semitone index (0=C) for a chord label, or -1 if unparseable."""
    if chord in ("N.C.", ""):
        return -1
    root = chord[:2] if len(chord) > 1 and chord[1] == "#" else chord[:1]
    return NOTE_NAMES.index(root) if root in NOTE_NAMES else -1


def _chord_distance_for_segmentation(pred: str, gt: str) -> float:
    """セグメンテーション用のコード距離（0=一致、1=不一致）"""
    if not pred or pred == "N.C.":
        return 1.0
    if not gt or gt == "N.C.":
        return 0.5
    pr = _parse_chord_root(pred)
    gr = _parse_chord_root(gt.replace("on", "/"))
    if pr < 0 or gr < 0:
        return 0.5
    if pr == gr:
        return 0.0
    return 1.0


def _segment_by_ground_truth(
    raw_predictions: list[tuple[float, str]],
    ground_truth: list[str],
    song_length: float,
) -> list[dict]:
    """
    正解のコード数に基づき、フレーム予測から最適な境界をDPで求める。
    モデルの予測と正解の構造を融合したセグメンテーション。
    """
    if not raw_predictions or not ground_truth:
        return []

    n_gt = len(ground_truth)
    times = np.array([t for t, _ in raw_predictions])
    preds = [c for _, c in raw_predictions]
    n_frames = len(preds)

    if n_frames < n_gt:
        logger.warning("Fewer frames (%d) than ground truth chords (%d), using proportional mapping", n_frames, n_gt)
        segments = []
        for i in range(n_gt):
            t_start = song_length * i / n_gt
            t_end = song_length * (i + 1) / n_gt
            segments.append({
                "start": round(t_start, 3),
                "end": round(t_end, 3),
                "chord": ground_truth[i].replace("on", "/"),
            })
        return segments

    # DP: cost[i, j] = フレーム0..iをjセグメントに分割したときの最小コスト
    INF = 1e9
    cost = np.full((n_frames + 1, n_gt + 1), INF)
    cost[0, 0] = 0.0
    prev_k = np.full((n_frames + 1, n_gt + 1), -1, dtype=np.int32)

    for i in range(1, n_frames + 1):
        for j in range(1, min(n_gt + 1, i + 1)):
            gt_chord = ground_truth[j - 1].replace("on", "/")
            best = INF
            best_k = -1
            for k in range(j - 1, i):
                seg_cost = 0.0
                for f in range(k, i):
                    seg_cost += _chord_distance_for_segmentation(preds[f], gt_chord)
                total = cost[k, j - 1] + seg_cost
                if total < best:
                    best = total
                    best_k = k
            cost[i, j] = best
            prev_k[i, j] = best_k

    if not np.isfinite(cost[n_frames, n_gt]):
        return []

    boundaries: list[tuple[int, int]] = []
    i, j = n_frames, n_gt
    while j > 0 and prev_k[i, j] >= 0:
        k = int(prev_k[i, j])
        boundaries.append((k, i))
        i, j = k, j - 1
    boundaries.reverse()

    segments = []
    for idx, (start_f, end_f) in enumerate(boundaries):
        if idx >= n_gt:
            break
        t_start = float(times[start_f]) if start_f < n_frames else 0.0
        if end_f > start_f and end_f <= n_frames:
            t_end = float(times[end_f - 1])
        elif end_f < n_frames:
            t_end = float(times[end_f])
        else:
            t_end = song_length
        if idx == n_gt - 1:
            t_end = song_length
        if t_end <= t_start:
            t_end = min(t_start + 0.5, song_length)
        chord = ground_truth[idx].replace("on", "/")
        segments.append({
            "start": round(t_start, 3),
            "end": round(t_end, 3),
            "chord": chord,
        })

    return segments


def _quantize_to_beats(
    raw_predictions: list[tuple[float, str]],
    beat_times: np.ndarray,
    song_length: float,
) -> list[tuple[float, float, str]]:
    """One chord per beat via majority vote. Returns (start, end, chord) tuples."""
    if len(beat_times) < 2 or len(raw_predictions) == 0:
        return []

    beat_ends = np.append(beat_times[1:], song_length)
    pred_idx = 0
    n_preds = len(raw_predictions)
    beat_chords: list[tuple[float, float, str]] = []

    for b_start, b_end in zip(beat_times, beat_ends):
        votes: list[str] = []
        while pred_idx < n_preds and raw_predictions[pred_idx][0] < b_end:
            t, chord = raw_predictions[pred_idx]
            if t >= b_start:
                votes.append(chord)
            pred_idx += 1

        if not votes:
            winner = beat_chords[-1][2] if beat_chords else "N.C."
        else:
            counter = Counter(votes)
            winner = counter.most_common(1)[0][0]

        beat_chords.append((b_start, b_end, winner))

    return beat_chords


def _eliminate_nc(beat_chords: list[tuple[float, float, str]]) -> list[tuple[float, float, str]]:
    """Replace N.C. beats with the nearest real chord."""
    result = list(beat_chords)

    for i in range(len(result)):
        if result[i][2] != "N.C.":
            continue

        replacement = None
        for j in range(i - 1, -1, -1):
            if result[j][2] != "N.C.":
                replacement = result[j][2]
                break
        if replacement is None:
            for j in range(i + 1, len(result)):
                if result[j][2] != "N.C.":
                    replacement = result[j][2]
                    break
        if replacement:
            result[i] = (result[i][0], result[i][1], replacement)

    return result


def _group_into_measures(
    beat_chords: list[tuple[float, float, str]],
    beats_per_measure: int = 4,
) -> list[dict]:
    """Group beat-level chords into measure-aligned segments."""
    segments: list[dict] = []
    n = len(beat_chords)

    for m_start_idx in range(0, n, beats_per_measure):
        m_end_idx = min(m_start_idx + beats_per_measure, n)
        measure_beats = beat_chords[m_start_idx:m_end_idx]

        cur_start = measure_beats[0][0]
        cur_chord = measure_beats[0][2]
        cur_end = measure_beats[0][1]

        for b_start, b_end, chord in measure_beats[1:]:
            if chord == cur_chord:
                cur_end = b_end
            else:
                segments.append({
                    "start": round(cur_start, 3),
                    "end": round(b_start, 3),
                    "chord": cur_chord,
                })
                cur_start = b_start
                cur_chord = chord
                cur_end = b_end

        segments.append({
            "start": round(cur_start, 3),
            "end": round(cur_end, 3),
            "chord": cur_chord,
        })

    return segments


def _merge_short_segments(
    segments: list[dict],
    tempo: float,
    min_beats: float = 2.0,
) -> list[dict]:
    """Merge segments shorter than min_beats into the longer neighbor.

    Target: most measures 1 chord, sometimes 2, rarely 3-4.
    """
    if len(segments) < 2:
        return segments

    beat_duration = 60.0 / max(tempo, 60)
    min_duration = min_beats * beat_duration

    result: list[dict] = []
    i = 0

    while i < len(segments):
        seg = segments[i]
        dur = seg["end"] - seg["start"]

        if dur >= min_duration:
            result.append(seg)
            i += 1
            continue

        prev = result[-1] if result else None
        nxt = segments[i + 1] if i + 1 < len(segments) else None

        if prev is None and nxt is None:
            result.append(seg)
            i += 1
            continue

        if prev is None:
            result.append(seg)
            i += 1
            continue

        if nxt is None:
            prev_dur = prev["end"] - prev["start"]
            if prev_dur >= dur:
                prev = {**prev, "end": seg["end"]}
                result[-1] = prev
            else:
                result.append(seg)
            i += 1
            continue

        prev_dur = prev["end"] - prev["start"]
        nxt_dur = nxt["end"] - nxt["start"]

        if prev_dur >= nxt_dur:
            prev = {**prev, "end": seg["end"]}
            result[-1] = prev
        else:
            nxt = {**nxt, "start": seg["start"]}
            segments[i + 1] = nxt
        i += 1

    return result


def _merge_consecutive_same_chord(segments: list[dict]) -> list[dict]:
    """Merge consecutive segments with the same chord (across measure boundaries)."""
    if len(segments) < 2:
        return segments

    result: list[dict] = [segments[0]]
    for seg in segments[1:]:
        if result[-1]["chord"] == seg["chord"]:
            result[-1] = {
                "start": result[-1]["start"],
                "end": seg["end"],
                "chord": seg["chord"],
            }
        else:
            result.append(seg)
    return result


def _detect_slash_and_ninth(
    segments: list[dict],
    y: np.ndarray,
    sr: int,
    tuning: float | None,
) -> list[dict]:
    """Post-process segments with chroma to add slash chords and 9th extensions."""
    chroma_bass = librosa.feature.chroma_cqt(
        y=y, sr=sr, hop_length=2048,
        tuning=tuning or 0.0,
        n_chroma=12,
        fmin=librosa.note_to_hz("C2"),
        n_octaves=2,
    )
    chroma_full = librosa.feature.chroma_cqt(
        y=y, sr=sr, hop_length=2048,
        tuning=tuning or 0.0,
        n_chroma=12,
        fmin=librosa.note_to_hz("C2"),
        n_octaves=6,
    )
    hop_dur = 2048 / sr

    result: list[dict] = []
    for seg in segments:
        chord = seg["chord"]
        if chord == "N.C.":
            result.append(seg)
            continue

        root_idx = _parse_chord_root(chord)
        if root_idx < 0:
            result.append(seg)
            continue

        # 短すぎるセグメント（0.5秒未満）はスラッシュ/9th拡張しない
        seg_duration = seg["end"] - seg["start"]
        if seg_duration < 0.5:
            result.append(seg)
            continue

        f_start = int(seg["start"] / hop_dur)
        f_end = max(f_start + 1, int(seg["end"] / hop_dur))
        f_end = min(f_end, chroma_bass.shape[1])
        f_start = min(f_start, f_end - 1)

        bass_avg = chroma_bass[:, f_start:f_end].mean(axis=1)
        full_avg = chroma_full[:, f_start:f_end].mean(axis=1)

        new_chord = chord

        bass_peak = int(np.argmax(bass_avg))
        sorted_bass = np.sort(bass_avg)[::-1]
        if (
            bass_peak != root_idx
            and sorted_bass[0] > sorted_bass[1] * 2.0
            and bass_avg[bass_peak] > bass_avg[root_idx] * 2.0
        ):
            new_chord = f"{chord}/{NOTE_NAMES[bass_peak]}"

        ninth_idx = (root_idx + 2) % 12
        ninth_energy = full_avg[ninth_idx]
        root_energy = full_avg[root_idx]
        is_seventh = any(
            chord.endswith(s) for s in ("7", "M7", "m7", "mM7", "m7b5", "dim7")
        )
        if is_seventh and ninth_energy > root_energy * 0.4:
            base = new_chord.split("/")[0] if "/" in new_chord else new_chord
            slash_part = "/" + new_chord.split("/")[1] if "/" in new_chord else ""

            if base.endswith("M7"):
                base = base[:-2] + "M9"
            elif base.endswith("m7"):
                base = base[:-2] + "m9"
            elif base.endswith("7"):
                base = base[:-1] + "9"

            new_chord = base + slash_part

        result.append({
            "start": seg["start"],
            "end": seg["end"],
            "chord": new_chord,
        })

    return result


# ---------------------------------------------------------------------------
# Enhanced post-processing helpers
# ---------------------------------------------------------------------------

# ダイアトニックコード定義（メジャーキー: I, ii, iii, IV, V, vi, vii°）
_DIATONIC_MAJOR = [
    (0, ""),    # I  = maj
    (2, "m"),   # ii = min
    (4, "m"),   # iii = min
    (5, ""),    # IV  = maj
    (7, ""),    # V   = maj
    (9, "m"),   # vi  = min
    (11, "dim"), # vii° = dim
]
# 7thまで拡張したダイアトニック
_DIATONIC_MAJOR_7TH = [
    (0, "M7"),   # IM7
    (2, "m7"),   # iim7
    (4, "m7"),   # iiim7
    (5, "M7"),   # IVM7
    (7, "7"),    # V7
    (9, "m7"),   # vim7
    (11, "m7b5"), # viim7b5
]
_DIATONIC_MINOR = [
    (0, "m"),   # i
    (2, "dim"), # ii°
    (3, ""),    # bIII
    (5, "m"),   # iv
    (7, "m"),   # v (natural), also V (harmonic)
    (8, ""),    # bVI
    (10, ""),   # bVII
]


def _get_diatonic_chords(key: str, mode: str) -> set[str]:
    """キーとモードからダイアトニックコードの集合を生成"""
    key_idx = NOTE_NAMES.index(key) if key in NOTE_NAMES else 0
    diatonic = set()

    if mode == "minor":
        templates = _DIATONIC_MINOR
    else:
        templates = _DIATONIC_MAJOR + _DIATONIC_MAJOR_7TH

    for interval, quality in templates:
        root = NOTE_NAMES[(key_idx + interval) % 12]
        diatonic.add(f"{root}{quality}")

    # ハーモニックマイナー: V7
    if mode == "minor":
        v_root = NOTE_NAMES[(key_idx + 7) % 12]
        diatonic.add(f"{v_root}")
        diatonic.add(f"{v_root}7")

    return diatonic


def _chord_base_name(chord: str) -> str:
    """スラッシュ以前のコード名を取得"""
    return chord.split("/")[0] if "/" in chord else chord


def _is_diatonic(chord: str, diatonic_set: set[str]) -> bool:
    """コードがダイアトニックセットに含まれるか"""
    base = _chord_base_name(chord)
    if base in diatonic_set:
        return True
    # add9, sus 等は基本コードで判定
    root = chord[:2] if len(chord) > 1 and chord[1] == "#" else chord[:1]
    return f"{root}" in diatonic_set or f"{root}m" in diatonic_set


def _apply_diatonic_filter(
    segments: list[dict],
    key: str,
    mode: str,
) -> list[dict]:
    """
    ダイアトニックフィルタ: 非ダイアトニックコードで前後がダイアトニックの場合、
    短いセグメントはダイアトニックの前後コードで置換を検討する。
    """
    diatonic = _get_diatonic_chords(key, mode)
    result = list(segments)

    for i in range(len(result)):
        chord = result[i]["chord"]
        if _is_diatonic(chord, diatonic):
            continue

        seg_dur = result[i]["end"] - result[i]["start"]
        # 長いセグメント（2秒以上）は意図的な非ダイアトニックの可能性
        if seg_dur >= 2.0:
            continue

        # 前後のコードを確認
        prev_chord = result[i - 1]["chord"] if i > 0 else None
        next_chord = result[i + 1]["chord"] if i < len(result) - 1 else None

        # 前後が同じダイアトニックコードなら、そのコードにマージ
        if (
            prev_chord
            and next_chord
            and prev_chord == next_chord
            and _is_diatonic(prev_chord, diatonic)
        ):
            result[i] = {**result[i], "chord": prev_chord}
            logger.debug("Diatonic filter: %s → %s at %.1fs", chord, prev_chord, result[i]["start"])

    return result


def _apply_confidence_correction(
    raw_predictions: list[tuple[float, str]],
    raw_confidences: list[float],
    confidence_threshold: float = 0.4,
) -> list[tuple[float, str]]:
    """
    低信頼度フレームを前後の高信頼度フレームのコードで補間する。
    """
    if not raw_predictions or not raw_confidences:
        return raw_predictions

    n = len(raw_predictions)
    result = list(raw_predictions)

    for i in range(n):
        if raw_confidences[i] >= confidence_threshold:
            continue

        # 前方の高信頼度フレームを探す
        prev_chord = None
        for j in range(i - 1, max(i - 20, -1), -1):
            if raw_confidences[j] >= confidence_threshold:
                prev_chord = raw_predictions[j][1]
                break

        # 後方の高信頼度フレームを探す
        next_chord = None
        for j in range(i + 1, min(i + 20, n)):
            if raw_confidences[j] >= confidence_threshold:
                next_chord = raw_predictions[j][1]
                break

        # 前後が同じコードなら補間
        if prev_chord and next_chord and prev_chord == next_chord:
            result[i] = (raw_predictions[i][0], prev_chord)
        elif prev_chord:
            result[i] = (raw_predictions[i][0], prev_chord)

    corrected = sum(1 for a, b in zip(raw_predictions, result) if a[1] != b[1])
    if corrected:
        logger.info("Confidence correction: %d/%d frames corrected", corrected, n)

    return result


def _merge_short_segments_enhanced(
    segments: list[dict],
    tempo: float,
    y: np.ndarray,
    sr: int,
    tuning: float | None,
    min_beats: float = 2.0,
) -> list[dict]:
    """
    chroma類似度を考慮したセグメントマージ。
    音響的に異なるセグメントのマージを防止する。
    """
    if len(segments) < 2:
        return segments

    beat_duration = 60.0 / max(tempo, 60)
    min_duration = min_beats * beat_duration

    # chroma特徴量を計算
    chroma = librosa.feature.chroma_cqt(
        y=y, sr=sr, hop_length=2048,
        tuning=tuning or 0.0, n_chroma=12,
    )
    hop_dur = 2048 / sr

    def _seg_chroma(seg: dict) -> np.ndarray:
        f_s = int(seg["start"] / hop_dur)
        f_e = max(f_s + 1, int(seg["end"] / hop_dur))
        f_e = min(f_e, chroma.shape[1])
        f_s = min(f_s, f_e - 1)
        return chroma[:, f_s:f_e].mean(axis=1)

    def _chroma_similarity(a: np.ndarray, b: np.ndarray) -> float:
        na, nb = np.linalg.norm(a), np.linalg.norm(b)
        if na < 1e-8 or nb < 1e-8:
            return 0.0
        return float(np.dot(a, b) / (na * nb))

    result: list[dict] = []
    i = 0

    while i < len(segments):
        seg = segments[i]
        dur = seg["end"] - seg["start"]

        if dur >= min_duration:
            result.append(seg)
            i += 1
            continue

        prev = result[-1] if result else None
        nxt = segments[i + 1] if i + 1 < len(segments) else None

        if prev is None:
            result.append(seg)
            i += 1
            continue

        seg_c = _seg_chroma(seg)

        if nxt is None:
            prev_sim = _chroma_similarity(seg_c, _seg_chroma(prev))
            if prev_sim > 0.85:
                result[-1] = {**prev, "end": seg["end"]}
            else:
                result.append(seg)
            i += 1
            continue

        prev_sim = _chroma_similarity(seg_c, _seg_chroma(prev))
        nxt_sim = _chroma_similarity(seg_c, _seg_chroma(nxt))

        # chroma類似度が低い場合、独立セグメントとして維持
        if prev_sim < 0.7 and nxt_sim < 0.7:
            result.append(seg)
            i += 1
            continue

        # 類似度が高い方にマージ
        if prev_sim >= nxt_sim:
            result[-1] = {**prev, "end": seg["end"]}
        else:
            segments[i + 1] = {**nxt, "start": seg["start"]}
        i += 1

    return result


class BTCChordDetector:
    def __init__(self):
        self._model = None
        self._config = None
        self._mean = None
        self._std = None
        self._idx_to_chord = None
        self._device = None
        self._available = False
        self._try_load()

    @property
    def available(self) -> bool:
        return self._available

    def _try_load(self):
        if not _WEIGHTS_PATH.exists():
            logger.warning("BTC weights not found at %s", _WEIGHTS_PATH)
            return
        if not _CONFIG_PATH.exists():
            logger.warning("BTC config not found at %s", _CONFIG_PATH)
            return

        try:
            import torch

            btc_root = str(_BTC_DIR)
            if btc_root not in sys.path:
                sys.path.insert(0, btc_root)

            from btc_model import BTC_model
            from utils.hparams import HParams
            from utils.mir_eval_modules import idx2voca_chord

            config = HParams.load(str(_CONFIG_PATH))
            self._config = config

            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            self._device = device

            model = BTC_model(config=config.model).to(device)
            checkpoint = torch.load(str(_WEIGHTS_PATH), map_location=device, weights_only=False)
            self._mean = checkpoint["mean"]
            self._std = checkpoint["std"]
            model.load_state_dict(checkpoint["model"])
            model.eval()
            self._model = model
            self._idx_to_chord = idx2voca_chord()
            self._available = True
            logger.info("BTC model loaded (170-class large vocab, device=%s)", device)
        except Exception:
            logger.error("Failed to load BTC model", exc_info=True)
            self._available = False

    def detect(
        self,
        file_path: str,
        a4_freq: float | None = None,
        ground_truth: list[str] | None = None,
        use_enhanced: bool = True,
    ) -> list[dict]:
        if not self._available:
            raise RuntimeError("BTC model is not available")

        import torch
        from utils.mir_eval_modules import audio_file_to_features

        tuning_semitones = None
        tuning_cqt = None
        if a4_freq is not None:
            tuning_semitones = _a4_to_tuning_offset(a4_freq)
            tuning_cqt = tuning_semitones
            logger.info("Using A4=%.1f Hz → tuning: %.3f semitones", a4_freq, tuning_semitones)
        else:
            y_tmp, sr_tmp = librosa.load(file_path, sr=22050, mono=True, duration=30)
            auto_tuning = librosa.estimate_tuning(y=y_tmp, sr=sr_tmp)
            if abs(auto_tuning) > 0.15:
                tuning_semitones = auto_tuning
                bins_per_semitone = self._config.feature['bins_per_octave'] / 12
                tuning_cqt = auto_tuning * bins_per_semitone
                logger.info("Auto-detected tuning: %.3f st → CQT offset: %.3f bins", auto_tuning, tuning_cqt)
            else:
                logger.info("Auto-detected tuning: %.3f st (within tolerance)", auto_tuning)

        feature, feature_per_second, song_length_second = audio_file_to_features(
            file_path, self._config, tuning=tuning_cqt
        )
        logger.info("CQT features: shape=%s, time_unit=%.4fs, song=%.1fs",
                     feature.shape, feature_per_second, song_length_second)

        feature = feature.T
        feature = (feature - self._mean) / self._std

        n_timestep = self._config.model['timestep']
        num_pad = n_timestep - (feature.shape[0] % n_timestep)
        if num_pad == n_timestep:
            num_pad = 0
        feature = np.pad(feature, ((0, num_pad), (0, 0)), mode="constant", constant_values=0)
        num_instance = feature.shape[0] // n_timestep

        time_unit = feature_per_second
        raw_predictions: list[tuple[float, str]] = []
        raw_confidences: list[float] = []

        with torch.no_grad():
            feature_tensor = torch.tensor(feature, dtype=torch.float32).unsqueeze(0).to(self._device)
            for t in range(num_instance):
                chunk = feature_tensor[:, n_timestep * t: n_timestep * (t + 1), :]
                encoder_output, _ = self._model.self_attn_layers(chunk)

                # output_layer.forward() は argmax 済みの Long 型を返すため、
                # logits を直接取得して softmax を自前で計算する
                logits = self._model.output_layer.output_projection(encoder_output)
                probs = torch.softmax(logits, dim=-1)  # (1, timestep, num_chords)
                probs = probs.squeeze(0)  # (timestep, num_chords)

                for i in range(n_timestep):
                    current_time = time_unit * (n_timestep * t + i)
                    if current_time > song_length_second:
                        break
                    frame_probs = probs[i]
                    chord_idx = int(torch.argmax(frame_probs).item())
                    confidence = float(frame_probs[chord_idx].item())
                    label = self._idx_to_chord[chord_idx]
                    display = _btc_label_to_display(label)
                    raw_predictions.append((current_time, display))
                    raw_confidences.append(confidence)

        logger.info("Raw BTC predictions: %d frames", len(raw_predictions))

        # --- Enhanced: 信頼度ベース補正 ---
        if use_enhanced and raw_confidences:
            avg_conf = sum(raw_confidences) / len(raw_confidences)
            low_conf_count = sum(1 for c in raw_confidences if c < 0.4)
            logger.info("Confidence stats: avg=%.3f, low(<0.4)=%d/%d",
                        avg_conf, low_conf_count, len(raw_confidences))
            raw_predictions = _apply_confidence_correction(
                raw_predictions, raw_confidences, confidence_threshold=0.4
            )

        if ground_truth and len(ground_truth) > 0:
            segments = _segment_by_ground_truth(
                raw_predictions,
                ground_truth,
                song_length_second,
            )
            logger.info("Ground truth-guided segmentation: %d segments", len(segments))
            y_beat, sr_beat = librosa.load(file_path, sr=22050, mono=True)
            segments = _detect_slash_and_ninth(
                segments, y_beat, sr_beat, tuning_semitones
            )
        else:
            y_beat, sr_beat = librosa.load(file_path, sr=22050, mono=True)
            tempo, beat_frames = librosa.beat.beat_track(y=y_beat, sr=sr_beat, units="frames")
            beat_times = librosa.frames_to_time(beat_frames, sr=sr_beat)

            if hasattr(tempo, '__len__'):
                tempo = float(tempo[0]) if len(tempo) > 0 else 120.0
            tempo = float(tempo)

            logger.info("Beat tracking: tempo=%.1f BPM, %d beats", tempo, len(beat_times))

            beat_chords = _quantize_to_beats(raw_predictions, beat_times, song_length_second)
            beat_chords = _eliminate_nc(beat_chords)

            # 1小節=4拍
            segments = _group_into_measures(beat_chords, beats_per_measure=4)

            # 小節跨ぎで同じコードを前の小節にマージ
            segments = _merge_consecutive_same_chord(segments)

            if use_enhanced:
                # Enhanced: chroma類似度を考慮したマージ
                segments = _merge_short_segments_enhanced(
                    segments, tempo, y_beat, sr_beat, tuning_semitones, min_beats=2.0
                )
            else:
                # 従来: 持続時間のみのマージ
                segments = _merge_short_segments(segments, tempo, min_beats=2.0)

            segments = _detect_slash_and_ninth(
                segments, y_beat, sr_beat, tuning_semitones
            )

            # --- Enhanced: ダイアトニックフィルタ ---
            if use_enhanced:
                # 既にメモリ上の y_beat からキーを推定（ファイル再読込を回避）
                _tuning_for_key = librosa.estimate_tuning(y=y_beat, sr=sr_beat)
                _chroma_key = librosa.feature.chroma_cqt(y=y_beat, sr=sr_beat, tuning=_tuning_for_key)
                _chroma_avg = np.mean(_chroma_key, axis=1)
                from analysis.key_detector import MAJOR_PROFILE, MINOR_PROFILE
                _best_corr, _best_key, _best_mode = -2.0, 0, "major"
                for _shift in range(12):
                    _cm = float(np.corrcoef(_chroma_avg, np.roll(MAJOR_PROFILE, _shift))[0, 1])
                    _cn = float(np.corrcoef(_chroma_avg, np.roll(MINOR_PROFILE, _shift))[0, 1])
                    if _cm > _best_corr:
                        _best_corr, _best_key, _best_mode = _cm, _shift, "major"
                    if _cn > _best_corr:
                        _best_corr, _best_key, _best_mode = _cn, _shift, "minor"
                _key_name = NOTE_NAMES[_best_key]
                logger.info("Applying diatonic filter (key=%s %s)", _key_name, _best_mode)
                segments = _apply_diatonic_filter(segments, _key_name, _best_mode)
                segments = _merge_consecutive_same_chord(segments)

        unique_chords = set(s["chord"] for s in segments)
        logger.info("Final: %d segments, %d unique chords", len(segments), len(unique_chords))
        preview = [s["chord"] for s in segments[:30]]
        logger.info("Progression (first 30): %s", " | ".join(preview))

        return segments

    def get_duration(self, file_path: str) -> float:
        return round(float(librosa.get_duration(path=file_path)), 3)
