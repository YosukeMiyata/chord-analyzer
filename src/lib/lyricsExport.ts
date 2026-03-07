import type { ChordSegment, LyricsSegment } from "./api";

interface ChordedLine {
  start: number;
  end: number;
  text: string;
  chords: { chord: string; position: number }[];
}

function buildChordedLines(
  lyrics: LyricsSegment[],
  chords: ChordSegment[]
): ChordedLine[] {
  return lyrics.map((seg) => {
    const lineChords: { chord: string; position: number }[] = [];
    let lastChord = "";

    for (const chord of chords) {
      if (chord.end <= seg.start || chord.start >= seg.end) continue;
      if (chord.chord === lastChord) continue;

      const relativePos =
        Math.max(0, chord.start - seg.start) /
        Math.max(seg.end - seg.start, 0.01);
      const charPos = Math.round(relativePos * seg.text.length);

      lineChords.push({
        chord: chord.chord,
        position: Math.min(charPos, seg.text.length),
      });
      lastChord = chord.chord;
    }

    return {
      start: seg.start,
      end: seg.end,
      text: seg.text,
      chords: lineChords,
    };
  });
}

function getChordsInRange(
  chords: ChordSegment[],
  startTime: number,
  endTime: number
): ChordSegment[] {
  return chords.filter(
    (c) => c.end > startTime && c.start < endTime
  );
}

function formatChordLine(chords: ChordSegment[], start: number, end: number): string {
  const inRange = getChordsInRange(chords, start, end).sort((a, b) => a.start - b.start);
  return inRange.map((c) => `[${c.chord}]`).join("");
}

function formatLyricsWithChords(line: ChordedLine): string {
  if (line.chords.length === 0) return line.text;

  const parts: string[] = [];
  let lastPos = 0;

  for (const { chord, position } of line.chords) {
    if (position > lastPos) {
      parts.push(line.text.slice(lastPos, position));
    }
    parts.push(`[${chord}]`);
    lastPos = position;
  }
  if (lastPos < line.text.length) {
    parts.push(line.text.slice(lastPos));
  }

  return parts.join("");
}

export function exportChordLyrics(
  chords: ChordSegment[],
  lyrics: LyricsSegment[],
  options?: { title?: string; artist?: string }
): string {
  const lines: string[] = [];

  if (options?.title || options?.artist) {
    const title = options.title ? `『${options.title}』` : "";
    const artist = options.artist ?? "";
    const header = [title, artist].filter(Boolean).join(" ");
    if (header) lines.push(`"${header}"`);
    lines.push("");
  }

  const chordedLines = buildChordedLines(lyrics, chords);
  const firstLyricsStart = lyrics.length > 0 ? lyrics[0].start : Infinity;

  if (chords.length > 0 && firstLyricsStart < Infinity) {
    const introChords = chords.filter((c) => c.end <= firstLyricsStart);
    if (introChords.length > 0) {
      const introStart = introChords[0].start;
      const introEnd = introChords[introChords.length - 1].end;
      const chordStr = formatChordLine(chords, introStart, introEnd);
      if (chordStr) lines.push(`"${chordStr}",`);
      lines.push("");
    }
  }

  const escape = (s: string) => s.replace(/"/g, '\\"');

  for (let i = 0; i < chordedLines.length; i++) {
    const line = chordedLines[i];
    const formatted = formatLyricsWithChords(line);
    const chordStr = formatChordLine(chords, line.start, line.end);

    const nextStart = i + 1 < chordedLines.length ? chordedLines[i + 1].start : line.end + 1;
    const gap = nextStart - line.end;
    const isSectionEnd = gap > 2 || i === chordedLines.length - 1;

    if (formatted) {
      lines.push(isSectionEnd ? `"${escape(formatted)}","]"` : `"${escape(formatted)}",`);
    } else if (chordStr) {
      lines.push(isSectionEnd ? `"${chordStr}","]"` : `"${chordStr}",`);
    } else if (isSectionEnd) {
      lines.push(`"]",`);
    }

    if (isSectionEnd) lines.push("");
  }

  return lines.join("\n").replace(/\n\n\n+/g, "\n\n").trim();
}
