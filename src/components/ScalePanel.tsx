import { useMemo } from "react";
import type { ChordSegment } from "../lib/api";
import {
  getRecommendedScales,
  NOTE_NAMES,
  getChordTones,
  parseChordRoot,
} from "../lib/scaleUtils";

interface ScalePanelProps {
  chords: ChordSegment[];
  currentTime: number;
  songKey: string;
  mode: string;
}

const PIANO_KEY_LAYOUT = [
  { note: "C", black: false },
  { note: "C#", black: true },
  { note: "D", black: false },
  { note: "D#", black: true },
  { note: "E", black: false },
  { note: "F", black: false },
  { note: "F#", black: true },
  { note: "G", black: false },
  { note: "G#", black: true },
  { note: "A", black: false },
  { note: "A#", black: true },
  { note: "B", black: false },
];

export function ScalePanel({ chords, currentTime, songKey, mode }: ScalePanelProps) {
  const currentChord = useMemo(() => {
    for (const chord of chords) {
      if (currentTime >= chord.start && currentTime < chord.end) {
        return chord.chord;
      }
    }
    return null;
  }, [chords, currentTime]);

  const recommendations = useMemo(() => {
    if (!currentChord) return [];
    return getRecommendedScales(currentChord, songKey, mode);
  }, [currentChord, songKey, mode]);

  const chordToneNames = useMemo(() => {
    if (!currentChord) return [];
    const toneIndices = getChordTones(currentChord);
    return toneIndices.map((i) => NOTE_NAMES[i]);
  }, [currentChord]);

  if (!currentChord || currentChord === "N.C.") {
    return (
      <div className="rounded-lg bg-[var(--color-surface)] border border-[var(--color-border)] p-4">
        <h3 className="text-sm font-bold text-[var(--color-text-muted)] mb-2">
          スケール
        </h3>
        <p className="text-xs text-[var(--color-text-muted)]">
          再生中のコードに対応するスケールが表示されます
        </p>
      </div>
    );
  }

  const topScale = recommendations[0];

  return (
    <div className="rounded-lg bg-[var(--color-surface)] border border-[var(--color-border)] p-4 space-y-3">
      <div className="flex items-center justify-between">
        <h3 className="text-sm font-bold">
          <span className="text-[var(--color-text-muted)]">スケール: </span>
          <span className="text-[var(--color-chord)]">{currentChord}</span>
        </h3>
      </div>

      {/* Mini piano keyboard */}
      {topScale && (
        <div className="flex gap-0.5 h-12">
          {PIANO_KEY_LAYOUT.map(({ note, black }) => {
            const isScaleNote = topScale.notes.includes(note as string);
            const isChordTone = (chordToneNames as string[]).includes(note);
            const isRoot = note === parseChordRoot(currentChord);

            let bgColor = black ? "#1a1d27" : "#374151";
            if (isRoot) bgColor = "#6366f1";
            else if (isChordTone) bgColor = "#22c55e";
            else if (isScaleNote) bgColor = "#f59e0b";

            return (
              <div
                key={note}
                className="flex-1 rounded-sm flex items-end justify-center pb-1 transition-colors"
                style={{
                  backgroundColor: bgColor,
                  opacity: isScaleNote || isChordTone ? 1 : 0.3,
                }}
                title={note}
              >
                <span className="text-[8px] text-white font-bold">
                  {(isScaleNote || isChordTone) ? note : ""}
                </span>
              </div>
            );
          })}
        </div>
      )}

      {/* Legend */}
      <div className="flex gap-3 text-[10px] text-[var(--color-text-muted)]">
        <span className="flex items-center gap-1">
          <span className="w-2 h-2 rounded-sm bg-[#6366f1]" /> ルート
        </span>
        <span className="flex items-center gap-1">
          <span className="w-2 h-2 rounded-sm bg-[#22c55e]" /> コードトーン
        </span>
        <span className="flex items-center gap-1">
          <span className="w-2 h-2 rounded-sm bg-[#f59e0b]" /> スケールノート
        </span>
      </div>

      {/* Scale recommendations */}
      <div className="space-y-1.5">
        {recommendations.map((rec, i) => (
          <div
            key={`${rec.name}-${rec.root}`}
            className={`flex items-center justify-between p-1.5 rounded text-xs ${
              i === 0
                ? "bg-[var(--color-accent)]/10 border border-[var(--color-accent)]/30"
                : "bg-[var(--color-surface-hover)]"
            }`}
          >
            <div>
              <span className="font-bold text-[var(--color-text)]">
                {rec.root} {rec.nameJa}
              </span>
              <span className="ml-2 text-[var(--color-text-muted)]">
                {rec.notes.join(" ")}
              </span>
            </div>
            <span className="text-[var(--color-accent)] font-mono">
              {Math.round(rec.compatibility * 100)}%
            </span>
          </div>
        ))}
      </div>
    </div>
  );
}
