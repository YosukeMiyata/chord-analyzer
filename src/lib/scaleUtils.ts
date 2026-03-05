const NOTE_NAMES = [
  "C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B",
] as const;

type NoteName = (typeof NOTE_NAMES)[number];

interface Scale {
  name: string;
  nameJa: string;
  intervals: number[];
}

const SCALES: Scale[] = [
  { name: "Ionian (Major)", nameJa: "イオニアン (メジャー)", intervals: [0, 2, 4, 5, 7, 9, 11] },
  { name: "Dorian", nameJa: "ドリアン", intervals: [0, 2, 3, 5, 7, 9, 10] },
  { name: "Phrygian", nameJa: "フリジアン", intervals: [0, 1, 3, 5, 7, 8, 10] },
  { name: "Lydian", nameJa: "リディアン", intervals: [0, 2, 4, 6, 7, 9, 11] },
  { name: "Mixolydian", nameJa: "ミクソリディアン", intervals: [0, 2, 4, 5, 7, 9, 10] },
  { name: "Aeolian (Minor)", nameJa: "エオリアン (マイナー)", intervals: [0, 2, 3, 5, 7, 8, 10] },
  { name: "Locrian", nameJa: "ロクリアン", intervals: [0, 1, 3, 5, 6, 8, 10] },
  { name: "Harmonic Minor", nameJa: "ハーモニックマイナー", intervals: [0, 2, 3, 5, 7, 8, 11] },
  { name: "Melodic Minor", nameJa: "メロディックマイナー", intervals: [0, 2, 3, 5, 7, 9, 11] },
  { name: "Blues", nameJa: "ブルース", intervals: [0, 3, 5, 6, 7, 10] },
  { name: "Pentatonic Major", nameJa: "メジャーペンタトニック", intervals: [0, 2, 4, 7, 9] },
  { name: "Pentatonic Minor", nameJa: "マイナーペンタトニック", intervals: [0, 3, 5, 7, 10] },
  { name: "Whole Tone", nameJa: "ホールトーン", intervals: [0, 2, 4, 6, 8, 10] },
  { name: "Diminished (HW)", nameJa: "コンビネーション・ディミニッシュ", intervals: [0, 1, 3, 4, 6, 7, 9, 10] },
  { name: "Altered", nameJa: "オルタード", intervals: [0, 1, 3, 4, 6, 8, 10] },
  { name: "Lydian Dominant", nameJa: "リディアンドミナント", intervals: [0, 2, 4, 6, 7, 9, 10] },
  { name: "Lydian b7", nameJa: "リディアンb7", intervals: [0, 2, 4, 6, 7, 9, 10] },
];

function noteIndex(note: string): number {
  return NOTE_NAMES.indexOf(note as NoteName);
}

function parseChordRoot(chord: string): string | null {
  if (chord === "N.C.") return null;
  const match = chord.match(/^([A-G]#?)/);
  return match ? match[1] : null;
}

function parseChordType(chord: string): string {
  const root = parseChordRoot(chord);
  if (!root) return "";
  let suffix = chord.slice(root.length);
  if (suffix.includes("/")) {
    suffix = suffix.split("/")[0];
  }
  return suffix;
}

function getChordTones(chord: string): number[] {
  const root = parseChordRoot(chord);
  if (!root) return [];
  const rootIdx = noteIndex(root);
  if (rootIdx < 0) return [];

  const type = parseChordType(chord);
  const templates: Record<string, number[]> = {
    "": [0, 4, 7],
    m: [0, 3, 7],
    "7": [0, 4, 7, 10],
    maj7: [0, 4, 7, 11],
    min7: [0, 3, 7, 10],
    m7: [0, 3, 7, 10],
    dim: [0, 3, 6],
    aug: [0, 4, 8],
    sus4: [0, 5, 7],
    sus2: [0, 2, 7],
    dim7: [0, 3, 6, 9],
    m7b5: [0, 3, 6, 10],
    "7sus4": [0, 5, 7, 10],
    add9: [0, 2, 4, 7],
    madd9: [0, 2, 3, 7],
    "9": [0, 2, 4, 7, 10],
    maj9: [0, 2, 4, 7, 11],
    min9: [0, 2, 3, 7, 10],
    "6": [0, 4, 7, 9],
    min6: [0, 3, 7, 9],
    aug7: [0, 4, 8, 10],
  };

  const intervals = templates[type] || [0, 4, 7];
  return intervals.map((i) => (rootIdx + i) % 12);
}

export interface ScaleRecommendation {
  name: string;
  nameJa: string;
  root: string;
  notes: string[];
  compatibility: number;
}

export function getRecommendedScales(
  chord: string,
  songKey: string,
  songMode: string
): ScaleRecommendation[] {
  const chordRoot = parseChordRoot(chord);
  if (!chordRoot) return [];

  const chordTones = getChordTones(chord);
  if (chordTones.length === 0) return [];

  const recommendations: ScaleRecommendation[] = [];

  const rootIdx = noteIndex(chordRoot);
  const keyIdx = noteIndex(songKey);

  for (const scale of SCALES) {
    const scaleNotes = scale.intervals.map((i) => (rootIdx + i) % 12);

    let matched = 0;
    for (const tone of chordTones) {
      if (scaleNotes.includes(tone)) {
        matched++;
      }
    }
    const compatibility = matched / chordTones.length;

    if (compatibility < 0.75) continue;

    let keyBonus = 0;
    if (keyIdx >= 0) {
      const keyScale =
        songMode === "minor"
          ? [0, 2, 3, 5, 7, 8, 10]
          : [0, 2, 4, 5, 7, 9, 11];
      const keyNotes = keyScale.map((i) => (keyIdx + i) % 12);
      let keyMatch = 0;
      for (const note of scaleNotes) {
        if (keyNotes.includes(note)) keyMatch++;
      }
      keyBonus = (keyMatch / scaleNotes.length) * 0.3;
    }

    recommendations.push({
      name: scale.name,
      nameJa: scale.nameJa,
      root: chordRoot,
      notes: scaleNotes.map((i) => NOTE_NAMES[i]),
      compatibility: Math.min(1, compatibility + keyBonus),
    });
  }

  recommendations.sort((a, b) => b.compatibility - a.compatibility);
  return recommendations.slice(0, 5);
}

export function getNoteColor(note: string, chordTones: string[]): string {
  if (chordTones.includes(note)) {
    return "var(--color-chord)";
  }
  return "var(--color-text-muted)";
}

export function isNoteInArray(note: string, arr: string[]): boolean {
  return arr.includes(note);
}

export { NOTE_NAMES, parseChordRoot, getChordTones };
