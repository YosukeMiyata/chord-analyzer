"""
正解コード進行と推定結果を比較し、精度メトリクスを算出する。

Metrics:
  - root_accuracy:    ルート音の一致率
  - quality_accuracy: コード品質（maj/min/7 等）の一致率
  - exact_accuracy:   コード名完全一致率
  - confusion_pairs:  誤認識頻度 TOP-10
"""

import logging
from collections import Counter

import numpy as np

logger = logging.getLogger(__name__)

NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

# Enharmonic mappings
_ENHARMONIC = {
    "Db": "C#", "Eb": "D#", "Fb": "E", "Gb": "F#",
    "Ab": "G#", "Bb": "A#", "Cb": "B",
}


def _normalize_chord(c: str) -> str:
    """比較用にコード名を正規化"""
    if not c or c in ("N.C.", "N", "X", ""):
        return ""
    s = c.strip().replace("on", "/")
    return s


def _parse_root_and_quality(chord: str) -> tuple[str, str]:
    """コード名からルート音と品質を分離"""
    s = _normalize_chord(chord)
    if not s:
        return ("", "")

    # スラッシュ以降を除去（ベース音）
    base = s.split("/")[0] if "/" in s else s

    # ルート音の抽出
    if len(base) > 1 and base[1] == "#":
        root = base[:2]
        quality = base[2:]
    elif len(base) > 1 and base[1] == "b":
        root = base[:2]
        quality = base[2:]
    else:
        root = base[:1]
        quality = base[1:]

    # Enharmonic normalization
    root = _ENHARMONIC.get(root, root)

    # 品質の正規化
    quality = _normalize_quality(quality)

    return (root, quality)


def _normalize_quality(q: str) -> str:
    """品質表記を正規化（M7→maj7, m→min 等）"""
    mapping = {
        "": "maj",
        "m": "min",
        "min": "min",
        "M7": "maj7",
        "maj7": "maj7",
        "m7": "min7",
        "min7": "min7",
        "7": "7",
        "dim": "dim",
        "dim7": "dim7",
        "aug": "aug",
        "sus2": "sus2",
        "sus4": "sus4",
        "m7b5": "m7b5",
        "mM7": "minmaj7",
        "minmaj7": "minmaj7",
        "add9": "add9",
        "9": "9",
        "m9": "min9",
        "M9": "maj9",
        "6": "6",
        "m6": "min6",
        "7sus4": "7sus4",
    }
    return mapping.get(q, q)


def _root_index(root: str) -> int:
    root = _ENHARMONIC.get(root, root)
    return NOTE_NAMES.index(root) if root in NOTE_NAMES else -1


def _align_by_time(
    detected: list[dict],
    ground_truth: list[str],
    song_length: float,
) -> list[tuple[str, str]]:
    """
    時間ベースで正解コードと検出コードを対応させる。
    正解コードは均等分割、検出は時間重複で対応付け。

    Returns: [(detected_chord, gt_chord), ...]
    """
    n_gt = len(ground_truth)
    if n_gt == 0 or len(detected) == 0:
        return []

    gt_duration = song_length / n_gt
    pairs: list[tuple[str, str]] = []

    for i, gt_chord in enumerate(ground_truth):
        gt_start = gt_duration * i
        gt_end = gt_duration * (i + 1)

        # この区間に最も重なる検出コードを見つける
        best_chord = ""
        best_overlap = 0.0
        for seg in detected:
            overlap_start = max(seg["start"], gt_start)
            overlap_end = min(seg["end"], gt_end)
            overlap = max(0, overlap_end - overlap_start)
            if overlap > best_overlap:
                best_overlap = overlap
                best_chord = seg.get("chord", "")

        pairs.append((best_chord, gt_chord))

    return pairs


def evaluate_chords(
    detected: list[dict],
    ground_truth: list[str],
    song_length: float,
) -> dict:
    """
    推定結果と正解コードを比較し、精度メトリクスを返す。

    Args:
        detected: 推定セグメント [{start, end, chord}, ...]
        ground_truth: 正解コード列（時系列順）
        song_length: 楽曲全体の長さ（秒）

    Returns:
        {
            root_accuracy: float,
            quality_accuracy: float,
            exact_accuracy: float,
            total_chords: int,
            confusion_pairs: [{pred, truth, count}, ...],
            detail: [{gt, pred, root_match, quality_match, exact_match}, ...],
        }
    """
    pairs = _align_by_time(detected, ground_truth, song_length)
    if not pairs:
        return {
            "root_accuracy": 0.0,
            "quality_accuracy": 0.0,
            "exact_accuracy": 0.0,
            "total_chords": 0,
            "confusion_pairs": [],
            "detail": [],
        }

    n = len(pairs)
    root_correct = 0
    quality_correct = 0
    exact_correct = 0
    confusion: Counter = Counter()
    detail: list[dict] = []

    for pred_chord, gt_chord in pairs:
        pred_norm = _normalize_chord(pred_chord)
        gt_norm = _normalize_chord(gt_chord)

        pred_root, pred_qual = _parse_root_and_quality(pred_chord)
        gt_root, gt_qual = _parse_root_and_quality(gt_chord)

        root_match = pred_root == gt_root and pred_root != ""
        qual_match = pred_qual == gt_qual
        exact = pred_norm == gt_norm and pred_norm != ""

        if root_match:
            root_correct += 1
        if root_match and qual_match:
            quality_correct += 1
        if exact:
            exact_correct += 1

        if not exact and pred_norm and gt_norm:
            confusion[(pred_norm, gt_norm)] += 1

        detail.append({
            "gt": gt_chord,
            "pred": pred_chord,
            "root_match": root_match,
            "quality_match": root_match and qual_match,
            "exact_match": exact,
        })

    confusion_pairs = [
        {"pred": k[0], "truth": k[1], "count": v}
        for k, v in confusion.most_common(10)
    ]

    metrics = {
        "root_accuracy": round(root_correct / n, 4),
        "quality_accuracy": round(quality_correct / n, 4),
        "exact_accuracy": round(exact_correct / n, 4),
        "total_chords": n,
        "confusion_pairs": confusion_pairs,
        "detail": detail,
    }

    logger.info(
        "Evaluation: root=%.1f%% quality=%.1f%% exact=%.1f%% (n=%d)",
        metrics["root_accuracy"] * 100,
        metrics["quality_accuracy"] * 100,
        metrics["exact_accuracy"] * 100,
        n,
    )

    return metrics
