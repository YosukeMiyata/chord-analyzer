const BACKEND_URL = "http://127.0.0.1:18234";

export interface ChordSegment {
  start: number;
  end: number;
  chord: string;
}

export interface AnalysisResult {
  chords: ChordSegment[];
  tempo: number;
  key: string;
  mode: string;
  duration: number;
}

export type AnalysisMode = "fast" | "standard" | "accurate";

export interface AnalyzeOptions {
  mode: AnalysisMode;
  removeVocals: boolean;
}

export async function analyzeAudio(
  filePath: string,
  options: AnalyzeOptions = { mode: "standard", removeVocals: false }
): Promise<AnalysisResult> {
  const response = await fetch(`${BACKEND_URL}/analyze`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      file_path: filePath,
      mode: options.mode,
      remove_vocals: options.removeVocals,
    }),
  });

  if (!response.ok) {
    const detail = await response.json().catch(() => ({}));
    throw new Error(detail.detail || `Analysis failed: ${response.status}`);
  }

  return response.json();
}

export interface LyricsWord {
  start: number;
  end: number;
  word: string;
}

export interface LyricsSegment {
  start: number;
  end: number;
  text: string;
}

export interface LyricsResult {
  language: string;
  language_probability: number;
  segments: LyricsSegment[];
  words: LyricsWord[];
}

export async function transcribeLyrics(
  filePath: string,
  language?: string
): Promise<LyricsResult> {
  const response = await fetch(`${BACKEND_URL}/lyrics`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ file_path: filePath, language: language ?? null }),
  });

  if (!response.ok) {
    const detail = await response.json().catch(() => ({}));
    throw new Error(detail.detail || `Transcription failed: ${response.status}`);
  }

  return response.json();
}

export async function checkBackendHealth(): Promise<boolean> {
  try {
    const response = await fetch(`${BACKEND_URL}/health`, {
      signal: AbortSignal.timeout(2000),
    });
    return response.ok;
  } catch {
    return false;
  }
}
