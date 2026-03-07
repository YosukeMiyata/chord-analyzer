import type { LyricsSegment } from "./api";

const LRC_LINE_RE = /^\[(\d{1,3}):(\d{2})(?:\.(\d{1,3}))?\]\s*(.*)$/;
const CHORD_BRACKET_RE = /\[([^\]]+)\]/g;

/** 「『タイトル』 アーティスト名」形式の先頭行からタイトル・アーティストを抽出 */
export function extractTitleArtist(text: string): { title: string; artist?: string } | null {
  const m = text.trim().match(/^『([^』]*)』\s*(.*)$/);
  if (m) {
    const artist = m[2].trim();
    return { title: m[1].trim(), artist: artist || undefined };
  }
  return null;
}

/** "AonC#" → "A/C#" 等の表記を正規化 */
function normalizeChordName(s: string): string {
  return s.replace(/on/g, "/");
}

/** 行から [Chord] を抽出 */
function extractChordsFromLine(line: string): string[] {
  const chords: string[] = [];
  let m: RegExpExecArray | null;
  const re = new RegExp(CHORD_BRACKET_RE.source, "g");
  while ((m = re.exec(line)) !== null) {
    chords.push(normalizeChordName(m[1]));
  }
  return chords;
}

/** [Chord] を除去した歌詞テキスト（末尾の ","]" 等も除去） */
function stripChordsFromLine(line: string): string {
  let s = line.replace(CHORD_BRACKET_RE, "").trim();
  s = s.replace(/,?\s*["']?\s*\]\s*["']?\s*$/, "").trim();
  return s;
}

/** コードのみの行か（歌詞がほぼない） */
function isChordsOnlyLine(line: string): boolean {
  const stripped = stripChordsFromLine(line);
  const hasChords = /\[[^\]]+\]/.test(line);
  const onlyPunct = /^[\s,"\]\.\,\:\;]*$/.test(stripped);
  return hasChords && (stripped.length === 0 || onlyPunct);
}

/** セクション区切り行か（"], や ] など） */
function isSectionSeparator(line: string): boolean {
  const stripped = line.trim();
  return /^["']?\s*\]\s*["']?\s*,?\s*$/.test(stripped) || stripped === '"],';
}

export type ParsedBlock =
  | { type: "chords"; chords: string[]; label: string }
  | { type: "lyrics"; lines: { text: string; chords: string[] }[] };

export interface ParsedChordLyricsResult {
  blocks: ParsedBlock[];
  title?: string;
  artist?: string;
}

/** 歌詞+コード形式（『タイトル』、[D][AonC#]、涙[D]があふれ 等）をパース */
export function parseChordLyricsFormat(
  content: string,
  duration: number,
): ParsedChordLyricsResult | null {
  const rawLines = content.split(/\r?\n/).map((l) => l.replace(/^"|"$/g, "").trim());
  const lines = rawLines.filter((l) => l.length > 0);
  if (lines.length === 0) return null;

  const blocks: ParsedBlock[] = [];
  let title: string | undefined;
  let artist: string | undefined;
  let i = 0;

  const first = lines[0];
  const meta = extractTitleArtist(first);
  if (meta) {
    title = meta.title;
    artist = meta.artist;
    i = 1;
  }

  const chordBlockIndices: number[] = [];
  while (i < lines.length) {
    const line = lines[i];
    if (isChordsOnlyLine(line)) {
      const chords = extractChordsFromLine(line);
      if (chords.length > 0) {
        chordBlockIndices.push(blocks.length);
        blocks.push({ type: "chords", chords, label: "間奏" });
      }
      i++;
      continue;
    }

    const lyricsBlock: { text: string; chords: string[] }[] = [];
    while (i < lines.length && !isChordsOnlyLine(lines[i])) {
      const ln = lines[i];
      if (isSectionSeparator(ln)) {
        i++;
        continue;
      }
      const chords = extractChordsFromLine(ln);
      const text = stripChordsFromLine(ln);
      if (text || chords.length > 0) {
        lyricsBlock.push({ text: text || "", chords });
      }
      i++;
    }
    if (lyricsBlock.length > 0) {
      blocks.push({ type: "lyrics", lines: lyricsBlock });
    }
  }

  if (blocks.length === 0) return null;

  for (let j = 0; j < chordBlockIndices.length; j++) {
    const idx = chordBlockIndices[j];
    const b = blocks[idx];
    if (b.type === "chords") {
      if (j === 0) b.label = "前奏";
      else if (j === chordBlockIndices.length - 1) b.label = "後奏";
      else b.label = "間奏";
    }
  }

  return { blocks, title, artist };
}

/** 正解のコード進行をフラットな配列に変換（バックエンドの ground_truth 用） */
export function flattenGroundTruthChords(parsed: ParsedChordLyricsResult): string[] {
  const chords: string[] = [];
  for (const block of parsed.blocks) {
    if (block.type === "chords") {
      chords.push(...block.chords);
    } else {
      for (const ln of block.lines) {
        chords.push(...ln.chords);
      }
    }
  }
  return chords;
}

export type DisplayBlockInput =
  | { type: "chords"; start: number; end: number; label: string }
  | { type: "lyrics"; segments: LyricsSegment[] };

/** 1コードあたりの秒数（前奏・間奏は短い） */
const SECONDS_PER_CHORD = 2;

/** 各ブロックのコード数を取得 */
function getBlockChordCount(block: ParsedBlock): number {
  if (block.type === "chords") return block.chords.length;
  return block.lines.reduce((s, ln) => s + ln.chords.length, 0);
}

/** 正解の構造に基づき、音声のコード列をアライメントして DisplayBlockInput を生成（実際のタイムスタンプを使用） */
export function alignGroundTruthToAudio(
  parsed: ParsedChordLyricsResult,
  chords: { start: number; end: number; chord: string }[],
  duration: number,
): DisplayBlockInput[] {
  if (chords.length === 0) {
    return parsedToDisplayBlocks(parsed, duration);
  }

  const totalGroundTruthChords = parsed.blocks.reduce(
    (sum, b) => sum + getBlockChordCount(b),
    0,
  );
  if (totalGroundTruthChords === 0) {
    return parsedToDisplayBlocks(parsed, duration);
  }

  const result: DisplayBlockInput[] = [];
  let chordIndex = 0;

  for (const block of parsed.blocks) {
    const gtCount = getBlockChordCount(block);
    const ratio = gtCount / totalGroundTruthChords;
    const assignCount = Math.max(
      1,
      Math.min(
        Math.round(chords.length * ratio),
        chords.length - chordIndex,
      ),
    );
    const actualCount = Math.min(assignCount, Math.max(0, chords.length - chordIndex));
    if (actualCount <= 0) break;

    if (block.type === "chords") {
      const start = chords[chordIndex].start;
      const end = chords[chordIndex + actualCount - 1].end;
      result.push({
        type: "chords",
        start,
        end,
        label: block.label,
      });
      chordIndex += actualCount;
    } else {
      const lines = block.lines;
      const lineChordCounts = lines.map((ln) => ln.chords.length);
      const totalLineChords = lineChordCounts.reduce((a, b) => a + b, 0);
      const segments: { start: number; end: number; text: string }[] = [];
      let subIdx = 0;
      const weightPerLine =
        totalLineChords > 0 ? lineChordCounts : lines.map(() => 1);
      const totalWeight = weightPerLine.reduce((a, b) => a + b, 0) || 1;

      for (let i = 0; i < lines.length; i++) {
        const subRatio = (weightPerLine[i] ?? 1) / totalWeight;
        const remaining = actualCount - subIdx;
        const subCount =
          i === lines.length - 1
            ? remaining
            : Math.max(1, Math.min(Math.round(actualCount * subRatio), remaining));
        if (chordIndex + subIdx >= chords.length || subCount <= 0) break;

        const segStart = chords[chordIndex + subIdx].start;
        const lastIdx = Math.min(chordIndex + subIdx + subCount - 1, chords.length - 1);
        const segEnd = chords[lastIdx].end;
        segments.push({ start: segStart, end: segEnd, text: lines[i].text });
        subIdx += subCount;
      }
      chordIndex += subIdx;
      if (segments.length > 0) {
        result.push({ type: "lyrics", segments });
      }
    }
  }

  return result;
}

/** ParsedChordLyricsResult を表示用ブロック列に変換（コード数・行数でタイミングを配分） */
export function parsedToDisplayBlocks(
  parsed: ParsedChordLyricsResult,
  duration: number,
): DisplayBlockInput[] {
  const result: DisplayBlockInput[] = [];
  let t = 0;

  const totalChordTime = parsed.blocks.reduce((sum, b) => {
    if (b.type === "chords") return sum + b.chords.length * SECONDS_PER_CHORD;
    return sum;
  }, 0);
  const totalLyricsLines = parsed.blocks.reduce((sum, b) => {
    if (b.type === "lyrics") return sum + b.lines.length;
    return sum;
  }, 0);
  const remainingTime = Math.max(0, duration - totalChordTime);
  const secondsPerLyricsLine = totalLyricsLines > 0 ? remainingTime / totalLyricsLines : 0;

  for (const block of parsed.blocks) {
    if (block.type === "chords") {
      const blockDuration = block.chords.length * SECONDS_PER_CHORD;
      result.push({
        type: "chords",
        start: t,
        end: t + blockDuration,
        label: block.label,
      });
      t += blockDuration;
    } else {
      const lineCount = block.lines.length;
      const blockDuration = lineCount * secondsPerLyricsLine;
      const lineInterval = lineCount > 0 ? blockDuration / lineCount : 0;
      const segments: LyricsSegment[] = block.lines.map((ln, i) => ({
        start: t + i * lineInterval,
        end: t + (i + 1) * lineInterval,
        text: ln.text,
      }));
      result.push({ type: "lyrics", segments });
      t += blockDuration;
    }
  }

  return result;
}

/** 歌詞+コード形式かどうかを簡易判定（[D][AonC#] 等のパターン） */
export function isChordLyricsFormat(content: string): boolean {
  const hasBracketChords = /\[[A-Ga-g#b][^\]\[]*\]/.test(content);
  const hasOnNotation = /\[[^\]]*on[^\]]*\]/.test(content);
  const hasTitlePattern = /『[^』]*』/.test(content);
  const hasMultipleChords = (content.match(/\[[A-Ga-g#b][^\]\[]*\]/g)?.length ?? 0) >= 2;
  return hasBracketChords && (hasOnNotation || hasTitlePattern || hasMultipleChords);
}

export function parseLrcContent(content: string, duration?: number): LyricsSegment[] {
  const lines = content.split(/\r?\n/);
  const entries: { time: number; text: string }[] = [];

  for (const line of lines) {
    const match = line.match(LRC_LINE_RE);
    if (match) {
      const minutes = parseInt(match[1], 10);
      const seconds = parseInt(match[2], 10);
      const centiseconds = match[3] ? parseInt(match[3].padEnd(3, "0").slice(0, 3), 10) : 0;
      const time = minutes * 60 + seconds + centiseconds / 1000;
      const text = match[4].trim();
      if (text) {
        entries.push({ time, text });
      }
    }
  }

  if (entries.length === 0) return [];

  entries.sort((a, b) => a.time - b.time);

  const segments: LyricsSegment[] = [];
  for (let i = 0; i < entries.length; i++) {
    const start = entries[i].time;
    const end = i + 1 < entries.length ? entries[i + 1].time : (duration ?? start + 5);
    segments.push({ start, end, text: entries[i].text });
  }

  return segments;
}

export function parsePlainTextLyrics(content: string, duration: number): LyricsSegment[] {
  const lines = content
    .split(/\r?\n/)
    .map((l) => l.trim())
    .filter((l) => l.length > 0);

  if (lines.length === 0) return [];

  const interval = duration / lines.length;
  return lines.map((text, i) => ({
    start: Math.round(i * interval * 1000) / 1000,
    end: Math.round((i + 1) * interval * 1000) / 1000,
    text,
  }));
}

export function parseLyricsFile(
  content: string,
  filename: string,
  duration?: number,
): LyricsSegment[] {
  const ext = filename.split(".").pop()?.toLowerCase();

  if (ext === "lrc" || content.match(LRC_LINE_RE)) {
    return parseLrcContent(content, duration);
  }

  return parsePlainTextLyrics(content, duration ?? 300);
}
