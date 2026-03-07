import { useState, useCallback, useRef } from "react";
import { analyzeAudio, type AnalysisResult, type AnalyzeOptions } from "../lib/api";

interface UseAnalysisReturn {
  result: AnalysisResult | null;
  isAnalyzing: boolean;
  error: string | null;
  analyze: (filePath: string, options?: AnalyzeOptions) => Promise<void>;
  cancelAnalysis: () => void;
  reset: () => void;
}

export function useAnalysis(): UseAnalysisReturn {
  const [result, setResult] = useState<AnalysisResult | null>(null);
  const [isAnalyzing, setIsAnalyzing] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const abortControllerRef = useRef<AbortController | null>(null);

  const analyze = useCallback(async (
    filePath: string,
    options: AnalyzeOptions = { mode: "standard", removeVocals: false }
  ) => {
    abortControllerRef.current?.abort();
    const controller = new AbortController();
    abortControllerRef.current = controller;

    setIsAnalyzing(true);
    setError(null);
    try {
      const data = await analyzeAudio(filePath, options, controller.signal);
      if (!controller.signal.aborted) {
        setResult(data);
      }
    } catch (e) {
      if ((e as Error).name !== "AbortError" && !controller.signal.aborted) {
        setError(e instanceof Error ? e.message : "Analysis failed");
      }
    } finally {
      // 現在アクティブなコントローラの場合のみ isAnalyzing を false に
      if (abortControllerRef.current === controller) {
        abortControllerRef.current = null;
        setIsAnalyzing(false);
      }
    }
  }, []);

  const cancelAnalysis = useCallback(() => {
    if (abortControllerRef.current) {
      abortControllerRef.current.abort();
    }
  }, []);

  const reset = useCallback(() => {
    setResult(null);
    setError(null);
  }, []);

  return { result, isAnalyzing, error, analyze, cancelAnalysis, reset };
}
