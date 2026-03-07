"""
正解のコード進行を使って、検出結果のコード名を補正する。

- DTW（動的計画法）で検出列と正解列を最適アライメント
- ルート音の一致度を考慮したコストで、検出数と正解数が異なる場合もロバストに補正
- 検出のタイミング（start/end）は維持しつつ、正解のコード名で置き換え
"""

import logging
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def _normalize_chord(c: str) -> str:
    """比較用にコード名を正規化（AonC# → A/C# 等）"""
    if not c or c == "N.C.":
        return ""
    s = c.strip().replace("on", "/")
    return s


def _chord_root_index(c: str) -> int:
    """ルート音の半音インデックス（0=C）。解析不可は -1"""
    s = _normalize_chord(c)
    if not s:
        return -1
    root = s[:2] if len(s) > 1 and s[1] in "#b" else s[:1]
    return NOTE_NAMES.index(root) if root in NOTE_NAMES else -1


def _chord_distance(det: str, gt: str) -> float:
    """
    コード間の距離（0=一致、1=完全不一致）。
    ルートが同じなら低コスト、異なれば高コスト。
    """
    dn = _normalize_chord(det)
    gn = _normalize_chord(gt)
    if not dn and not gn:
        return 0.0
    if not dn or not gn:
        return 1.0
    if dn == gn:
        return 0.0
    dr = _chord_root_index(det)
    gr = _chord_root_index(gt)
    if dr < 0 or gr < 0:
        return 0.5
    if dr == gr:
        return 0.2
    return 1.0


def _dtw_align(
    detected: list[dict[str, Any]],
    ground_truth: list[str],
) -> list[int]:
    """
    DTWで検出列と正解列をアライメントし、
    各検出セグメントに対応する正解インデックスを返す。
    """
    n = len(detected)
    m = len(ground_truth)
    if n == 0 or m == 0:
        return []

    cost = np.full((n + 1, m + 1), np.inf)
    cost[0, 0] = 0.0
    prev: dict[tuple[int, int], tuple[int, int]] = {}

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d = _chord_distance(
                detected[i - 1].get("chord", ""),
                ground_truth[j - 1],
            )
            candidates = [
                (cost[i - 1, j - 1], (i - 1, j - 1)),
                (cost[i - 1, j], (i - 1, j)),
                (cost[i, j - 1], (i, j - 1)),
            ]
            best_val = min(c[0] for c in candidates)
            best_prev = min(candidates, key=lambda x: x[0])[1]
            cost[i, j] = d + best_val
            prev[(i, j)] = best_prev

    path: list[tuple[int, int]] = []
    i, j = n, m
    while i > 0 and j > 0:
        path.append((i - 1, j - 1))
        i, j = prev.get((i, j), (i - 1, j - 1))

    path.reverse()
    mapping = [-1] * n
    for di, gj in path:
        mapping[di] = gj
    for i in range(n):
        if mapping[i] < 0:
            mapping[i] = min(max(0, int(m * i / n)), m - 1)
    return mapping


def apply_ground_truth(
    detected: list[dict[str, Any]],
    ground_truth: list[str],
) -> list[dict[str, Any]]:
    """
    検出結果に正解のコード進行を適用する。

    DTWで最適アライメントを求め、各検出セグメントに対応する正解コードで
    chord を置き換える。タイミング（start/end）は検出結果のまま維持。

    Args:
        detected: 検出結果 [{start, end, chord}, ...]
        ground_truth: 正解のコード列（時系列順）

    Returns:
        補正後の chord セグメント列
    """
    if not detected or not ground_truth:
        return detected

    n_det = len(detected)
    n_gt = len(ground_truth)
    gt_normalized = [_normalize_chord(c) for c in ground_truth]

    mapping = _dtw_align(detected, ground_truth)

    result: list[dict[str, Any]] = []
    for i, seg in enumerate(detected):
        j = mapping[i] if i < len(mapping) else min(i * n_gt // n_det, n_gt - 1)
        j = max(0, min(j, n_gt - 1))
        chord_gt = gt_normalized[j]
        result.append({
            "start": seg["start"],
            "end": seg["end"],
            "chord": chord_gt if chord_gt else seg.get("chord", "N.C."),
        })

    logger.info(
        "Ground truth applied (DTW): %d detected ↔ %d ground truth",
        n_det,
        n_gt,
    )
    return result
