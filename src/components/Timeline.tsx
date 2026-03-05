import { useRef, useEffect, useMemo } from "react";
import type { ChordSegment } from "../lib/api";
import { getChordColor } from "../lib/chordUtils";

interface TimelineProps {
  chords: ChordSegment[];
  currentTime: number;
  duration: number;
  onSeek: (time: number) => void;
}

export function Timeline({ chords, currentTime, duration, onSeek }: TimelineProps) {
  const containerRef = useRef<HTMLDivElement>(null);
  const activeRef = useRef<HTMLDivElement>(null);

  const activeIndex = useMemo(() => {
    for (let i = 0; i < chords.length; i++) {
      if (currentTime >= chords[i].start && currentTime < chords[i].end) {
        return i;
      }
    }
    return -1;
  }, [chords, currentTime]);

  useEffect(() => {
    if (activeRef.current && containerRef.current) {
      const container = containerRef.current;
      const active = activeRef.current;
      const containerRect = container.getBoundingClientRect();
      const activeRect = active.getBoundingClientRect();

      const scrollLeft =
        active.offsetLeft - container.offsetLeft - containerRect.width / 2 + activeRect.width / 2;
      container.scrollTo({ left: scrollLeft, behavior: "smooth" });
    }
  }, [activeIndex]);

  if (chords.length === 0) {
    return (
      <div className="flex items-center justify-center h-20 rounded-lg bg-[var(--color-surface)] border border-[var(--color-border)] text-[var(--color-text-muted)]">
        解析結果がここに表示されます
      </div>
    );
  }

  return (
    <div
      ref={containerRef}
      className="flex gap-1 overflow-x-auto py-3 px-2 rounded-lg bg-[var(--color-surface)] border border-[var(--color-border)]"
    >
      {chords.map((chord, i) => {
        const widthPercent = ((chord.end - chord.start) / duration) * 100;
        const minWidth = Math.max(widthPercent * 10, 48);
        const isActive = i === activeIndex;

        return (
          <div
            key={`${chord.start}-${chord.chord}`}
            ref={isActive ? activeRef : undefined}
            onClick={() => onSeek(chord.start)}
            className="flex-shrink-0 flex flex-col items-center justify-center rounded-md cursor-pointer transition-all duration-150 px-2 py-2 hover:scale-105"
            style={{
              minWidth: `${minWidth}px`,
              backgroundColor: isActive
                ? getChordColor(chord.chord)
                : "var(--color-surface-hover)",
              color: isActive ? "#fff" : "var(--color-text)",
              borderWidth: 2,
              borderColor: isActive
                ? getChordColor(chord.chord)
                : "transparent",
              opacity: isActive ? 1 : 0.8,
            }}
          >
            <span className="text-sm font-bold whitespace-nowrap">
              {chord.chord}
            </span>
          </div>
        );
      })}
    </div>
  );
}
