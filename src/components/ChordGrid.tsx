import { useMemo, useState, useRef, useEffect, useCallback } from "react";
import type { ChordSegment } from "../lib/api";
import { getChordColor, chordToDegree } from "../lib/chordUtils";

interface ChordGridProps {
  chords: ChordSegment[];
  currentTime: number;
  songKey: string;
  mode: string;
  showDegree: boolean;
  tempo: number;
  onSeek: (time: number) => void;
  onChordUpdate?: (index: number, newChord: string) => void;
}

interface MeasureData {
  measureIndex: number;
  startTime: number;
  endTime: number;
  cells: MeasureCell[];
}

interface MeasureCell {
  chordIndex: number;
  chord: string;
  beatSpan: number;
  startTime: number;
}

/** 1行あたりの拍数。4小節分=16拍で1行表示（本来の1小節=4拍の4倍） */
const BEATS_PER_ROW = 16;

function buildMeasures(
  chords: ChordSegment[],
  tempo: number,
  beatsPerMeasure: number = BEATS_PER_ROW,
): MeasureData[] {
  if (chords.length === 0 || tempo <= 0) return [];

  const beatDuration = 60 / tempo;
  const measureDuration = beatDuration * beatsPerMeasure;
  const songEnd = chords[chords.length - 1].end;
  const numMeasures = Math.ceil(songEnd / measureDuration);
  const measures: MeasureData[] = [];

  let chordIdx = 0;
  let lastRowLastChord: string | null = null;

  for (let m = 0; m < numMeasures; m++) {
    const mStart = m * measureDuration;
    const mEnd = (m + 1) * measureDuration;
    const cells: MeasureCell[] = [];

    while (chordIdx < chords.length && chords[chordIdx].start < mEnd) {
      const c = chords[chordIdx];
      const segStart = Math.max(c.start, mStart);
      const segEnd = Math.min(c.end, mEnd);
      const durationInMeasure = segEnd - segStart;
      const beatSpan = Math.max(1, Math.round(durationInMeasure / beatDuration));

      const isFirstCellOfRow = cells.length === 0;
      const sameAsPrevRow = isFirstCellOfRow && lastRowLastChord === c.chord;

      if (sameAsPrevRow && measures.length > 0) {
        const prevCells = measures[measures.length - 1].cells;
        const lastCell = prevCells[prevCells.length - 1];
        lastCell.beatSpan += beatSpan;
        lastRowLastChord = c.chord; // マージした場合も次の行の判定用に保持
      } else {
        cells.push({
          chordIndex: chordIdx,
          chord: c.chord,
          beatSpan,
          startTime: c.start,
        });
      }

      if (c.end <= mEnd) {
        chordIdx++;
      } else {
        break;
      }
    }

    if (cells.length > 0) {
      lastRowLastChord = cells[cells.length - 1].chord;
      measures.push({
        measureIndex: m,
        startTime: mStart,
        endTime: mEnd,
        cells,
      });
    }
    // cells.length === 0 の場合はマージのみ行ったので lastRowLastChord は上で設定済み
  }

  for (const measure of measures) {
    const totalSpan = measure.cells.reduce((sum, cell) => sum + cell.beatSpan, 0);
    if (totalSpan > beatsPerMeasure) {
      const scale = beatsPerMeasure / totalSpan;
      for (const cell of measure.cells) {
        cell.beatSpan = Math.max(1, Math.round(cell.beatSpan * scale));
      }
    }
  }

  return measures;
}

export function ChordGrid({
  chords,
  currentTime,
  songKey,
  mode,
  showDegree,
  tempo,
  onSeek,
  onChordUpdate,
}: ChordGridProps) {
  const [editingIndex, setEditingIndex] = useState<number | null>(null);
  const [editValue, setEditValue] = useState("");
  const inputRef = useRef<HTMLInputElement>(null);
  const activeRowRef = useRef<HTMLDivElement>(null);

  const activeChordIndex = useMemo(() => {
    for (let i = 0; i < chords.length; i++) {
      if (currentTime >= chords[i].start && currentTime < chords[i].end) {
        return i;
      }
    }
    return -1;
  }, [chords, currentTime]);

  const measures = useMemo(
    () => buildMeasures(chords, tempo),
    [chords, tempo],
  );

  useEffect(() => {
    if (editingIndex !== null && inputRef.current) {
      inputRef.current.focus();
      inputRef.current.select();
    }
  }, [editingIndex]);

  useEffect(() => {
    if (activeRowRef.current) {
      activeRowRef.current.scrollIntoView({ behavior: "smooth", block: "nearest" });
    }
  }, [activeChordIndex]);

  const startEditing = useCallback(
    (index: number, currentChord: string) => {
      if (!onChordUpdate) return;
      setEditingIndex(index);
      setEditValue(currentChord);
    },
    [onChordUpdate],
  );

  const commitEdit = useCallback(() => {
    if (editingIndex === null) return;
    const trimmed = editValue.trim();
    if (trimmed && onChordUpdate) {
      onChordUpdate(editingIndex, trimmed);
    }
    setEditingIndex(null);
    setEditValue("");
  }, [editingIndex, editValue, onChordUpdate]);

  const cancelEdit = useCallback(() => {
    setEditingIndex(null);
    setEditValue("");
  }, []);

  if (chords.length === 0) return null;

  return (
    <div className="flex-1 overflow-y-auto rounded-lg bg-[var(--color-surface)] border border-[var(--color-border)]" style={{ padding: "12px" }}>
      <div className="flex flex-col" style={{ gap: "2px" }}>
        {measures.map((measure) => {
          const isActiveRow = measure.cells.some(
            (c) => c.chordIndex === activeChordIndex,
          );

          return (
            <div
              key={measure.measureIndex}
              ref={isActiveRow ? activeRowRef : undefined}
              className="flex items-stretch"
              style={{ gap: "2px", minHeight: "44px" }}
            >
              <div
                className="flex items-center justify-center text-xs text-[var(--color-text-muted)] shrink-0"
                style={{ width: "32px" }}
              >
                {measure.measureIndex + 1}
              </div>

              <div className="flex flex-1" style={{ gap: "2px" }}>
                {measure.cells.map((cell, cellIdx) => {
                  const isActive = cell.chordIndex === activeChordIndex;
                  const isEditing = cell.chordIndex === editingIndex;

                  return (
                    <div
                      key={`${measure.measureIndex}-${cellIdx}`}
                      className={`flex flex-col items-center justify-center rounded cursor-pointer transition-all ${
                        isActive
                          ? "ring-2 ring-[var(--color-accent)] ring-offset-1 ring-offset-[var(--color-surface)]"
                          : "hover:brightness-110"
                      }`}
                      style={{
                        flex: cell.beatSpan,
                        backgroundColor: getChordColor(cell.chord),
                        padding: "4px 6px",
                        minWidth: 0,
                      }}
                      onClick={() => {
                        if (!isEditing) onSeek(cell.startTime);
                      }}
                      onDoubleClick={(e) => {
                        e.stopPropagation();
                        startEditing(cell.chordIndex, cell.chord);
                      }}
                      title={onChordUpdate ? "ダブルクリックで編集" : undefined}
                    >
                      {isEditing ? (
                        <input
                          ref={inputRef}
                          type="text"
                          value={editValue}
                          onChange={(e) => setEditValue(e.target.value)}
                          onKeyDown={(e) => {
                            if (e.key === "Enter") {
                              e.preventDefault();
                              commitEdit();
                            } else if (e.key === "Escape") {
                              e.preventDefault();
                              cancelEdit();
                            }
                          }}
                          onBlur={commitEdit}
                          onClick={(e) => e.stopPropagation()}
                          className="w-full text-center text-xs font-bold rounded border border-white/50 bg-black/30 text-white outline-none"
                          style={{ maxWidth: "80px" }}
                        />
                      ) : (
                        <>
                          <span className="font-bold text-white text-xs leading-tight truncate w-full text-center">
                            {cell.chord}
                          </span>
                          {showDegree && (
                            <span className="text-white/70 text-[10px] leading-tight truncate w-full text-center">
                              {chordToDegree(cell.chord, songKey, mode)}
                            </span>
                          )}
                        </>
                      )}
                    </div>
                  );
                })}
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}
