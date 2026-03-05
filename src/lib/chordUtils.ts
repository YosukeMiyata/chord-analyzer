const NOTE_NAMES = [
  "C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B",
] as const;

const DEGREE_NAMES_MAJOR = [
  "I", "bII", "II", "bIII", "III", "IV", "#IV", "V", "bVI", "VI", "bVII", "VII",
];

const DEGREE_NAMES_MINOR = [
  "I", "bII", "II", "bIII", "III", "IV", "#IV", "V", "bVI", "VI", "bVII", "VII",
];

export function noteToIndex(note: string): number {
  return NOTE_NAMES.indexOf(note as (typeof NOTE_NAMES)[number]);
}

export function chordToDegree(
  chord: string,
  key: string,
  mode: string
): string {
  if (chord === "N.C.") return "N.C.";

  const rootMatch = chord.match(/^([A-G]#?)/);
  if (!rootMatch) return chord;

  const root = rootMatch[1];
  const suffix = chord.slice(root.length);

  const keyIdx = noteToIndex(key);
  const rootIdx = noteToIndex(root);
  if (keyIdx < 0 || rootIdx < 0) return chord;

  const interval = (rootIdx - keyIdx + 12) % 12;
  const degreeNames =
    mode === "minor" ? DEGREE_NAMES_MINOR : DEGREE_NAMES_MAJOR;
  const degree = degreeNames[interval];

  return `${degree}${suffix}`;
}

export function formatTime(seconds: number): string {
  const min = Math.floor(seconds / 60);
  const sec = Math.floor(seconds % 60);
  return `${min}:${sec.toString().padStart(2, "0")}`;
}

const CHORD_COLORS: Record<string, string> = {
  maj: "#22c55e",
  min: "#3b82f6",
  "7": "#f59e0b",
  maj7: "#8b5cf6",
  min7: "#06b6d4",
  dim: "#ef4444",
  aug: "#ec4899",
  sus4: "#84cc16",
  sus2: "#14b8a6",
  dim7: "#dc2626",
  m7b5: "#f97316",
  "7sus4": "#a3e635",
};

export function getChordColor(chord: string): string {
  if (chord === "N.C.") return "#4b5563";

  for (const [type, color] of Object.entries(CHORD_COLORS)) {
    const rootMatch = chord.match(/^[A-G]#?/);
    if (rootMatch) {
      const suffix = chord.slice(rootMatch[0].length);
      if (suffix === "" && type === "maj") return color;
      if (suffix === "m" && type === "min") return color;
      if (suffix === type) return color;
    }
  }
  return "#6366f1";
}
