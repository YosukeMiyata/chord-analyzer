import { useMemo } from "react";
import type { ChordSegment } from "../lib/api";
import { formatTime, getChordColor, chordToDegree } from "../lib/chordUtils";

interface ChordGridProps {
  chords: ChordSegment[];
  currentTime: number;
  songKey: string;
  mode: string;
  showDegree: boolean;
  onSeek: (time: number) => void;
}

export function ChordGrid({
  chords,
  currentTime,
  songKey,
  mode,
  showDegree,
  onSeek,
}: ChordGridProps) {
  const activeIndex = useMemo(() => {
    for (let i = 0; i < chords.length; i++) {
      if (currentTime >= chords[i].start && currentTime < chords[i].end) {
        return i;
      }
    }
    return -1;
  }, [chords, currentTime]);

  if (chords.length === 0) {
    return null;
  }

  return (
    <div className="flex-1 overflow-y-auto rounded-lg bg-[var(--color-surface)] border border-[var(--color-border)]">
      <table className="w-full text-sm">
        <thead className="sticky top-0 bg-[var(--color-surface)] border-b border-[var(--color-border)]">
          <tr className="text-[var(--color-text-muted)]">
            <th className="text-left px-4 py-2 w-16">#</th>
            <th className="text-left px-4 py-2 w-24">時間</th>
            <th className="text-left px-4 py-2">コード</th>
            {showDegree && (
              <th className="text-left px-4 py-2">ディグリー</th>
            )}
            <th className="text-right px-4 py-2 w-20">長さ</th>
          </tr>
        </thead>
        <tbody>
          {chords.map((chord, i) => {
            const isActive = i === activeIndex;
            const durationSec = chord.end - chord.start;

            return (
              <tr
                key={`${chord.start}-${chord.chord}`}
                onClick={() => onSeek(chord.start)}
                className={`cursor-pointer transition-colors ${
                  isActive
                    ? "bg-[var(--color-accent)]/15"
                    : "hover:bg-[var(--color-surface-hover)]"
                }`}
              >
                <td className="px-4 py-1.5 text-[var(--color-text-muted)]">
                  {i + 1}
                </td>
                <td className="px-4 py-1.5 font-mono text-[var(--color-text-muted)]">
                  {formatTime(chord.start)}
                </td>
                <td className="px-4 py-1.5">
                  <span
                    className="inline-flex items-center px-2 py-0.5 rounded font-bold text-white text-xs"
                    style={{ backgroundColor: getChordColor(chord.chord) }}
                  >
                    {chord.chord}
                  </span>
                </td>
                {showDegree && (
                  <td className="px-4 py-1.5 text-[var(--color-text-muted)]">
                    {chordToDegree(chord.chord, songKey, mode)}
                  </td>
                )}
                <td className="px-4 py-1.5 text-right font-mono text-[var(--color-text-muted)]">
                  {durationSec.toFixed(1)}s
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}
