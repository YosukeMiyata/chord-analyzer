import { fetch as tauriFetch } from "@tauri-apps/plugin-http";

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
  a4Freq?: number;
  /** 正解のコード進行（時系列順のフラット配列）。指定時は検出結果を補正する */
  groundTruth?: string[];
}

async function fetchWithRetry(
  url: string,
  options: RequestInit & { signal?: AbortSignal },
  maxRetries: number = 3,
  timeoutMs: number = 300000,
): Promise<Response> {
  let lastError: Error | null = null;

  for (let attempt = 0; attempt < maxRetries; attempt++) {
    try {
      const controller = new AbortController();
      const timeoutId = setTimeout(() => controller.abort(), timeoutMs);
      if (options.signal) {
        options.signal.addEventListener("abort", () => {
          clearTimeout(timeoutId);
          controller.abort();
        });
      }

      const response = await tauriFetch(url, {
        ...options,
        signal: controller.signal,
      });

      clearTimeout(timeoutId);
      return response;
    } catch (e) {
      lastError = e instanceof Error ? e : new Error(String(e));
      console.warn(`Fetch attempt ${attempt + 1}/${maxRetries} failed:`, lastError.message);

      if (attempt < maxRetries - 1) {
        const delay = Math.min(1000 * Math.pow(2, attempt), 5000);
        await new Promise((r) => setTimeout(r, delay));
      }
    }
  }

  throw lastError ?? new Error("Request failed after retries");
}

export async function analyzeAudio(
  filePath: string,
  options: AnalyzeOptions = { mode: "standard", removeVocals: false },
  signal?: AbortSignal
): Promise<AnalysisResult> {
  const response = await fetchWithRetry(
    `${BACKEND_URL}/analyze`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        file_path: filePath,
        mode: options.mode,
        remove_vocals: options.removeVocals,
        a4_freq: options.a4Freq ?? null,
        ground_truth: options.groundTruth ?? null,
      }),
      signal,
    },
    3,
    900000,
  );

  if (!response.ok) {
    const detail = await response.json().catch(() => ({}));
    throw new Error(detail.detail || `解析に失敗しました (${response.status})`);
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
  const response = await fetchWithRetry(
    `${BACKEND_URL}/lyrics`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ file_path: filePath, language: language ?? null }),
    },
    3,
    600000,
  );

  if (!response.ok) {
    const detail = await response.json().catch(() => ({}));
    throw new Error(detail.detail || `歌詞の取得に失敗しました (${response.status})`);
  }

  return response.json();
}

export async function checkBackendHealth(): Promise<boolean> {
  try {
    const controller = new AbortController();
    const timeoutId = setTimeout(() => controller.abort(), 3000);
    const response = await tauriFetch(`${BACKEND_URL}/health`, {
      method: "GET",
      signal: controller.signal,
    });
    clearTimeout(timeoutId);
    return response.ok;
  } catch {
    return false;
  }
}
