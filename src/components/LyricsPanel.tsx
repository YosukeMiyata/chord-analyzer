import { useRef, useEffect, useMemo } from "react";
import type { LyricsSegment, ChordSegment } from "../lib/api";
import { getChordColor } from "../lib/chordUtils";

interface LyricsPanelProps {
  lyrics: LyricsSegment[];
  chords: ChordSegment[];
  currentTime: number;
  isLoading: boolean;
  onSeek: (time: number) => void;
}

function getChordAtTime(chords: ChordSegment[], time: number): string | null {
  for (const chord of chords) {
    if (time >= chord.start && time < chord.end) {
      return chord.chord;
    }
  }
  return null;
}

export function LyricsPanel({
  lyrics,
  chords,
  currentTime,
  isLoading,
  onSeek,
}: LyricsPanelProps) {
  const containerRef = useRef<HTMLDivElement>(null);
  const activeRef = useRef<HTMLDivElement>(null);

  const activeIndex = useMemo(() => {
    for (let i = 0; i < lyrics.length; i++) {
      if (currentTime >= lyrics[i].start && currentTime < lyrics[i].end) {
        return i;
      }
    }
    return -1;
  }, [lyrics, currentTime]);

  useEffect(() => {
    if (activeRef.current && containerRef.current) {
      activeRef.current.scrollIntoView({
        behavior: "smooth",
        block: "center",
      });
    }
  }, [activeIndex]);

  if (isLoading) {
    return (
      <div className="flex items-center justify-center h-full rounded-lg bg-[var(--color-surface)] border border-[var(--color-border)]">
        <div className="flex items-center gap-2">
          <div className="w-4 h-4 border-2 border-[var(--color-accent)] border-t-transparent rounded-full animate-spin" />
          <span className="text-sm text-[var(--color-text-muted)]">歌詞を取得中...</span>
        </div>
      </div>
    );
  }

  if (lyrics.length === 0) {
    return (
      <div className="flex items-center justify-center h-full rounded-lg bg-[var(--color-surface)] border border-[var(--color-border)] text-[var(--color-text-muted)] text-sm">
        歌詞データなし
      </div>
    );
  }

  return (
    <div
      ref={containerRef}
      className="flex-1 overflow-y-auto rounded-lg bg-[var(--color-surface)] border border-[var(--color-border)] p-4 space-y-2"
    >
      {lyrics.map((segment, i) => {
        const isActive = i === activeIndex;
        const chord = getChordAtTime(chords, segment.start);

        return (
          <div
            key={`${segment.start}-${i}`}
            ref={isActive ? activeRef : undefined}
            onClick={() => onSeek(segment.start)}
            className={`flex items-start gap-3 p-2 rounded cursor-pointer transition-all ${
              isActive
                ? "bg-[var(--color-accent)]/10 scale-[1.01]"
                : "hover:bg-[var(--color-surface-hover)]"
            }`}
          >
            {chord && (
              <span
                className="flex-shrink-0 px-2 py-0.5 rounded text-xs font-bold text-white mt-0.5"
                style={{ backgroundColor: getChordColor(chord) }}
              >
                {chord}
              </span>
            )}
            <span
              className={`text-sm leading-relaxed ${
                isActive
                  ? "text-[var(--color-text)] font-medium"
                  : "text-[var(--color-text-muted)]"
              }`}
            >
              {segment.text}
            </span>
          </div>
        );
      })}
    </div>
  );
}
