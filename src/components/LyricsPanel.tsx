import { useRef, useEffect, useMemo, useState, useCallback } from "react";
import { save } from "@tauri-apps/plugin-dialog";
import { writeTextFile } from "@tauri-apps/plugin-fs";
import type { LyricsSegment, ChordSegment } from "../lib/api";
import type { DisplayBlockInput } from "../lib/lyricsParser";
import { getChordColor } from "../lib/chordUtils";
import { exportChordLyrics } from "../lib/lyricsExport";

interface LyricsPanelProps {
  lyrics: LyricsSegment[];
  chords: ChordSegment[];
  /** 歌詞+コード形式でパースした場合のブロック（指定時は lyrics より優先） */
  displayBlocksInput?: DisplayBlockInput[] | null;
  currentTime: number;
  isLoading: boolean;
  lyricsError: string | null;
  onSeek: (time: number) => void;
  onImportLyrics?: () => void;
  onLyricsUpdate?: (index: number, newText: string) => void;
  onDisplayBlocksUpdate?: (blocks: DisplayBlockInput[]) => void;
  songTitle?: string;
  artist?: string;
}

interface ChordedLine {
  lineIndex: number;
  start: number;
  end: number;
  text: string;
  chords: { chord: string; position: number }[];
}

type DisplayBlock =
  | { type: "chords"; chords: ChordSegment[]; start: number; end: number; label: string }
  | { type: "lyrics"; line: ChordedLine };

function buildChordedLine(
  seg: LyricsSegment,
  chords: ChordSegment[],
  prevLineLastChord: string | null = null,
): ChordedLine {
  const lineChords: { chord: string; position: number }[] = [];
  let lastChord = "";
  let isFirstChord = true;

  for (const chord of chords) {
    if (chord.end <= seg.start || chord.start >= seg.end) continue;
    if (chord.chord === lastChord) continue;
    // 行跨ぎ: 前行の最後のコードと同じなら、この行の先頭では表示しない（前行にマージ）
    if (isFirstChord && prevLineLastChord !== null && chord.chord === prevLineLastChord) {
      continue;
    }
    isFirstChord = false;

    const relativePos =
      Math.max(0, chord.start - seg.start) / Math.max(seg.end - seg.start, 0.01);
    const charPos = Math.round(relativePos * seg.text.length);

    lineChords.push({
      chord: chord.chord,
      position: Math.min(charPos, seg.text.length),
    });
    lastChord = chord.chord;
  }

  return {
    lineIndex: 0,
    start: seg.start,
    end: seg.end,
    text: seg.text,
    chords: lineChords,
  };
}

/** コードの中心がセグメント内にあるか */
function chordCenterInSegment(c: ChordSegment, seg: LyricsSegment): boolean {
  const center = (c.start + c.end) / 2;
  return center >= seg.start && center <= seg.end;
}

function buildDisplayBlocks(lyrics: LyricsSegment[], chords: ChordSegment[]): DisplayBlock[] {
  const blocks: DisplayBlock[] = [];

  if (chords.length === 0 && lyrics.length === 0) return blocks;
  if (lyrics.length === 0) {
    if (chords.length > 0) {
      blocks.push({
        type: "chords",
        chords,
        start: chords[0].start,
        end: chords[chords.length - 1].end,
        label: "前奏",
      });
    }
    return blocks;
  }

  const firstStart = lyrics[0].start;
  const lastEnd = lyrics[lyrics.length - 1].end;

  const introChords = chords.filter((c) => c.end <= firstStart);
  if (introChords.length > 0) {
    blocks.push({
      type: "chords",
      chords: introChords,
      start: introChords[0].start,
      end: introChords[introChords.length - 1].end,
      label: "前奏",
    });
  }

  let prevLineLastChord: string | null = null;
  for (let i = 0; i < lyrics.length; i++) {
    const seg = lyrics[i];
    // コードの中心がセグメント内にあるもののみ歌詞行に割り当て（間奏が歌詞の上に乗らないように）
    const lyricsChords = chords.filter((c) => chordCenterInSegment(c, seg));
    const line = buildChordedLine(seg, lyricsChords, prevLineLastChord);
    line.lineIndex = i;
    prevLineLastChord = line.chords.length > 0 ? line.chords[line.chords.length - 1].chord : null;
    blocks.push({ type: "lyrics", line });

    if (i + 1 < lyrics.length) {
      const nextSeg = lyrics[i + 1];
      const gapStart = seg.end;
      const gapEnd = nextSeg.start;
      const gapDuration = gapEnd - gapStart;
      // 間奏: ギャップが0.5秒以上かつ、コードの中心がギャップ内にあるもの
      const interludeChords =
        gapDuration >= 0.5
          ? chords.filter((c) => {
              const center = (c.start + c.end) / 2;
              return center > gapStart && center < gapEnd;
            })
          : [];
      if (interludeChords.length > 0) {
        blocks.push({
          type: "chords",
          chords: interludeChords,
          start: interludeChords[0].start,
          end: interludeChords[interludeChords.length - 1].end,
          label: "間奏",
        });
      }
    }
  }

  const outroChords = chords.filter((c) => c.start >= lastEnd);
  if (outroChords.length > 0) {
    blocks.push({
      type: "chords",
      chords: outroChords,
      start: outroChords[0].start,
      end: outroChords[outroChords.length - 1].end,
      label: "後奏",
    });
  }

  return blocks;
}

/** 歌詞+コード形式のブロック入力から表示ブロックを構築（間奏を歌詞から分離） */
function buildDisplayBlocksFromInput(
  input: DisplayBlockInput[],
  chords: ChordSegment[],
): DisplayBlock[] {
  const blocks: DisplayBlock[] = [];
  let lyricsIndex = 0;
  let prevLineLastChord: string | null = null;

  for (const block of input) {
    if (block.type === "chords") {
      const blockChords = chords.filter((c) => {
        const center = (c.start + c.end) / 2;
        return center >= block.start && center < block.end;
      });
      blocks.push({
        type: "chords",
        chords: blockChords,
        start: block.start,
        end: block.end,
        label: block.label,
      });
      prevLineLastChord = null;
    } else {
      for (let i = 0; i < block.segments.length; i++) {
        const seg = block.segments[i];
        const lyricsChords = chords.filter((c) => chordCenterInSegment(c, seg));
        const line = buildChordedLine(seg, lyricsChords, prevLineLastChord);
        line.lineIndex = lyricsIndex++;
        prevLineLastChord = line.chords.length > 0 ? line.chords[line.chords.length - 1].chord : null;
        blocks.push({ type: "lyrics", line });
      }
    }
  }

  return blocks;
}

function ChordOnlyBlock({
  block,
  currentTime,
  onSeek,
  activeRef,
}: {
  block: { type: "chords"; chords: ChordSegment[]; start: number; end: number; label: string };
  currentTime: number;
  onSeek: (time: number) => void;
  activeRef: React.RefObject<HTMLDivElement | null>;
}) {
  const isActive = currentTime >= block.start && currentTime < block.end;
  return (
    <div
      ref={isActive ? activeRef : undefined}
      onClick={() => onSeek(block.start)}
      className={`cursor-pointer rounded transition-all ${
        isActive
          ? "bg-[var(--color-accent)]/10"
          : "hover:bg-[var(--color-surface-hover)]"
      }`}
      style={{ padding: "4px 8px" }}
    >
      <div className="text-[10px] text-[var(--color-text-muted)] mb-0.5">
        {block.label}
      </div>
      <div className="flex flex-wrap gap-1">
        {block.chords.map((c, i) => (
          <span
            key={i}
            className="font-bold text-xs px-1.5 py-0.5 rounded"
            style={{ backgroundColor: getChordColor(c.chord), color: "white" }}
          >
            {c.chord}
          </span>
        ))}
      </div>
    </div>
  );
}

function ChordLine({
  line,
  isActive,
  onSeek,
  activeRef,
  onStartEdit,
}: {
  line: ChordedLine;
  isActive: boolean;
  onSeek: (time: number) => void;
  activeRef: React.RefObject<HTMLDivElement | null>;
  onStartEdit?: (index: number, text: string) => void;
}) {
  const chordRow = useMemo(() => {
    if (line.chords.length === 0) return null;

    const parts: React.ReactNode[] = [];
    let prevEnd = 0;

    for (let i = 0; i < line.chords.length; i++) {
      const { chord, position } = line.chords[i];
      const spacerLen = Math.max(0, position - prevEnd);
      if (spacerLen > 0) {
        parts.push(
          <span key={`sp-${i}`} className="invisible">
            {"x".repeat(spacerLen)}
          </span>
        );
      }
      parts.push(
        <span
          key={`ch-${i}`}
          className="font-bold text-xs mr-2"
          style={{ color: getChordColor(chord) }}
        >
          {chord}
        </span>
      );
      prevEnd = position + chord.length;
    }

    return parts;
  }, [line.chords]);

  return (
    <div
      ref={isActive ? activeRef : undefined}
      onClick={() => onSeek(line.start)}
      className={`cursor-pointer rounded transition-all ${
        isActive
          ? "bg-[var(--color-accent)]/10"
          : "hover:bg-[var(--color-surface-hover)]"
      }`}
      style={{ padding: "4px 8px" }}
    >
      {chordRow && (
        <div className="leading-tight whitespace-pre" style={{ minHeight: "18px" }}>
          {chordRow}
        </div>
      )}
      <div
        className={`text-sm leading-relaxed ${
          isActive
            ? "text-[var(--color-text)] font-medium"
            : "text-[var(--color-text-muted)]"
        }`}
        onDoubleClick={(e) => {
          if (onStartEdit) {
            e.stopPropagation();
            onStartEdit(line.lineIndex, line.text);
          }
        }}
        title={onStartEdit ? "ダブルクリックで編集" : undefined}
      >
        {line.text}
      </div>
    </div>
  );
}

function EditableLine({
  line,
  editValue,
  onCommit,
  onCancel,
  onChange,
  activeRef,
}: {
  line: ChordedLine;
  editValue: string;
  onCommit: () => void;
  onCancel: () => void;
  onChange: (val: string) => void;
  activeRef: React.RefObject<HTMLDivElement | null>;
}) {
  const inputRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    inputRef.current?.focus();
    inputRef.current?.select();
  }, []);

  const chordRow = useMemo(() => {
    if (line.chords.length === 0) return null;
    const parts: React.ReactNode[] = [];
    let prevEnd = 0;
    for (let i = 0; i < line.chords.length; i++) {
      const { chord, position } = line.chords[i];
      const spacerLen = Math.max(0, position - prevEnd);
      if (spacerLen > 0) {
        parts.push(<span key={`sp-${i}`} className="invisible">{"x".repeat(spacerLen)}</span>);
      }
      parts.push(
        <span key={`ch-${i}`} className="font-bold text-xs mr-2" style={{ color: getChordColor(chord) }}>
          {chord}
        </span>
      );
      prevEnd = position + chord.length;
    }
    return parts;
  }, [line.chords]);

  return (
    <div ref={activeRef} className="rounded bg-[var(--color-accent)]/5" style={{ padding: "4px 8px" }}>
      {chordRow && (
        <div className="leading-tight whitespace-pre" style={{ minHeight: "18px" }}>
          {chordRow}
        </div>
      )}
      <input
        ref={inputRef}
        type="text"
        value={editValue}
        onChange={(e) => onChange(e.target.value)}
        onKeyDown={(e) => {
          if (e.key === "Enter") { e.preventDefault(); onCommit(); }
          else if (e.key === "Escape") { e.preventDefault(); onCancel(); }
        }}
        onBlur={onCommit}
        onClick={(e) => e.stopPropagation()}
        className="w-full px-1 py-0.5 text-sm rounded border border-[var(--color-accent)] bg-[var(--color-bg)] text-[var(--color-text)] outline-none focus:ring-1 focus:ring-[var(--color-accent)]"
      />
    </div>
  );
}

export function LyricsPanel({
  lyrics,
  chords,
  displayBlocksInput,
  currentTime,
  isLoading,
  lyricsError,
  onSeek,
  onImportLyrics,
  onLyricsUpdate,
  onDisplayBlocksUpdate,
  songTitle,
  artist,
}: LyricsPanelProps) {
  const containerRef = useRef<HTMLDivElement>(null);
  const activeRef = useRef<HTMLDivElement>(null);

  const [editingIndex, setEditingIndex] = useState<number | null>(null);
  const [editValue, setEditValue] = useState("");
  const [exportFeedback, setExportFeedback] = useState<string | null>(null);

  const lyricsForExport = useMemo(() => {
    if (displayBlocksInput && displayBlocksInput.length > 0) {
      const segs: LyricsSegment[] = [];
      for (const b of displayBlocksInput) {
        if (b.type === "lyrics") segs.push(...b.segments);
      }
      return segs;
    }
    return lyrics;
  }, [lyrics, displayBlocksInput]);

  const handleCopyExport = useCallback(() => {
    const text = exportChordLyrics(chords, lyricsForExport, { title: songTitle, artist });
    navigator.clipboard.writeText(text).then(
      () => {
        setExportFeedback("コピーしました");
        setTimeout(() => setExportFeedback(null), 2000);
      },
      () => setExportFeedback("コピー失敗"),
    );
  }, [chords, lyricsForExport, songTitle, artist]);

  const handleSaveExport = useCallback(async () => {
    const text = exportChordLyrics(chords, lyricsForExport, { title: songTitle, artist });
    const path = await save({
      filters: [{ name: "テキスト", extensions: ["txt"] }],
      defaultPath: songTitle ? `${songTitle}_lyrics.txt` : "lyrics.txt",
    });
    if (path) {
      try {
        await writeTextFile(path, text);
        setExportFeedback("保存しました");
        setTimeout(() => setExportFeedback(null), 2000);
      } catch {
        setExportFeedback("保存失敗");
      }
    }
  }, [chords, lyricsForExport, songTitle, artist]);

  const displayBlocks = useMemo(() => {
    if (displayBlocksInput && displayBlocksInput.length > 0) {
      return buildDisplayBlocksFromInput(displayBlocksInput, chords);
    }
    return buildDisplayBlocks(lyrics, chords);
  }, [lyrics, chords, displayBlocksInput]);

  const activeBlockIndex = useMemo(() => {
    for (let i = 0; i < displayBlocks.length; i++) {
      const b = displayBlocks[i];
      const start = b.type === "chords" ? b.start : b.line.start;
      const end = b.type === "chords" ? b.end : b.line.end;
      if (currentTime >= start && currentTime < end) return i;
    }
    return -1;
  }, [displayBlocks, currentTime]);

  useEffect(() => {
    if (activeRef.current && containerRef.current && editingIndex === null) {
      activeRef.current.scrollIntoView({
        behavior: "smooth",
        block: "center",
      });
    }
  }, [activeBlockIndex, editingIndex]);

  const startEditing = useCallback(
    (index: number, text: string) => {
      if (!onLyricsUpdate && !onDisplayBlocksUpdate) return;
      setEditingIndex(index);
      setEditValue(text);
    },
    [onLyricsUpdate, onDisplayBlocksUpdate],
  );

  const commitEdit = useCallback(() => {
    if (editingIndex === null) return;
    const trimmed = editValue.trim();
    if (trimmed) {
      if (displayBlocksInput && onDisplayBlocksUpdate) {
        let idx = 0;
        const next = displayBlocksInput.map((b) => {
          if (b.type !== "lyrics") return b;
          const segs = b.segments.map((s) =>
            idx++ === editingIndex ? { ...s, text: trimmed } : s
          );
          return { ...b, segments: segs };
        });
        onDisplayBlocksUpdate(next);
      } else if (onLyricsUpdate) {
        onLyricsUpdate(editingIndex, trimmed);
      }
    }
    setEditingIndex(null);
    setEditValue("");
  }, [editingIndex, editValue, onLyricsUpdate, onDisplayBlocksUpdate, displayBlocksInput]);

  const cancelEdit = useCallback(() => {
    setEditingIndex(null);
    setEditValue("");
  }, []);

  if (isLoading) {
    return (
      <div className="flex flex-col flex-1 overflow-hidden rounded-lg bg-[var(--color-surface)] border border-[var(--color-border)]">
        <div className="flex items-center justify-between border-b border-[var(--color-border)] px-3 py-1.5 shrink-0">
          <div className="flex items-center gap-2">
            <div className="w-4 h-4 border-2 border-[var(--color-accent)] border-t-transparent rounded-full animate-spin" />
            <span className="text-sm text-[var(--color-text-muted)]">歌詞を取得中...</span>
          </div>
          {onImportLyrics && (
            <button
              onClick={onImportLyrics}
              className="px-2 py-0.5 text-xs rounded border border-[var(--color-border)] text-[var(--color-text-muted)] hover:bg-[var(--color-surface-hover)] transition-colors"
            >
              歌詞読込（正解で上書き）
            </button>
          )}
        </div>
        <div className="flex-1 flex items-center justify-center px-4">
          <span className="text-sm text-[var(--color-text-muted)] text-center">
            音声から歌詞を推定しています。正解の歌詞がある場合は上記ボタンから読み込めます。
          </span>
        </div>
      </div>
    );
  }

  if (lyricsError) {
    return (
      <div className="flex flex-col items-center justify-center h-full rounded-lg bg-[var(--color-surface)] border border-[var(--color-border)] p-4 gap-2">
        <span className="text-red-400 text-sm font-medium">歌詞の取得に失敗しました</span>
        <span className="text-xs text-[var(--color-text-muted)] text-center max-w-[250px] break-words">
          {lyricsError}
        </span>
        {onImportLyrics && (
          <button
            onClick={onImportLyrics}
            className="mt-2 px-3 py-1 text-xs rounded bg-[var(--color-accent)] text-white hover:bg-[var(--color-accent-hover)] transition-colors"
          >
            歌詞ファイルを読み込む
          </button>
        )}
      </div>
    );
  }

  const hasContent = displayBlocksInput?.length ? true : lyrics.length > 0 || chords.length > 0;
  if (!hasContent) {
    return (
      <div className="flex flex-col items-center justify-center h-full rounded-lg bg-[var(--color-surface)] border border-[var(--color-border)] text-[var(--color-text-muted)] text-sm gap-2">
        <span>歌詞データなし</span>
        {onImportLyrics && (
          <button
            onClick={onImportLyrics}
            className="px-3 py-1 text-xs rounded bg-[var(--color-accent)] text-white hover:bg-[var(--color-accent-hover)] transition-colors"
          >
            歌詞ファイルを読み込む
          </button>
        )}
      </div>
    );
  }

  return (
    <div className="flex flex-col flex-1 overflow-hidden rounded-lg bg-[var(--color-surface)] border border-[var(--color-border)]">
      <div className="flex items-center justify-end gap-2 border-b border-[var(--color-border)] px-3 py-1.5">
        {onImportLyrics && (
          <button
            onClick={onImportLyrics}
            className="px-2 py-0.5 text-xs rounded border border-[var(--color-border)] text-[var(--color-text-muted)] hover:bg-[var(--color-surface-hover)] transition-colors"
          >
            歌詞読込
          </button>
        )}
        {((displayBlocksInput?.length ?? 0) > 0 || (lyrics.length > 0 && chords.length > 0)) && (
          <>
            <button
              onClick={handleCopyExport}
              className="px-2 py-0.5 text-xs rounded border border-[var(--color-border)] text-[var(--color-text-muted)] hover:bg-[var(--color-surface-hover)] transition-colors"
              title="クリップボードにコピー"
            >
              {exportFeedback === "コピーしました" ? "コピーしました" : "コピー"}
            </button>
            <button
              onClick={handleSaveExport}
              className="px-2 py-0.5 text-xs rounded border border-[var(--color-border)] text-[var(--color-text-muted)] hover:bg-[var(--color-surface-hover)] transition-colors"
              title="ファイルに保存"
            >
              {exportFeedback === "保存しました" || exportFeedback === "保存失敗" ? exportFeedback : "保存"}
            </button>
          </>
        )}
      </div>
      <div
        ref={containerRef}
        className="flex-1 overflow-y-auto"
        style={{ padding: "16px" }}
      >
        <div className="space-y-1">
          {displayBlocks.map((block, idx) => {
            if (block.type === "chords") {
              return (
                <ChordOnlyBlock
                  key={`chords-${block.start}-${idx}`}
                  block={block}
                  currentTime={currentTime}
                  onSeek={onSeek}
                  activeRef={activeRef}
                />
              );
            }
            const line = block.line;
            const isActive = idx === activeBlockIndex;
            return line.lineIndex === editingIndex ? (
              <EditableLine
                key={`edit-${line.start}-${line.lineIndex}`}
                line={line}
                editValue={editValue}
                onCommit={commitEdit}
                onCancel={cancelEdit}
                onChange={setEditValue}
                activeRef={activeRef}
              />
            ) : (
              <ChordLine
                key={`${line.start}-${line.lineIndex}`}
                line={line}
                isActive={isActive}
                onSeek={onSeek}
                activeRef={activeRef}
                onStartEdit={onLyricsUpdate || onDisplayBlocksUpdate ? startEditing : undefined}
              />
            );
          })}
        </div>
      </div>
    </div>
  );
}
