import { useState, useCallback } from "react";
import { analyzeAudio, type AnalysisResult, type AnalyzeOptions } from "../lib/api";

interface UseAnalysisReturn {
  result: AnalysisResult | null;
  isAnalyzing: boolean;
  error: string | null;
  analyze: (filePath: string, options?: AnalyzeOptions) => Promise<void>;
  reset: () => void;
}

export function useAnalysis(): UseAnalysisReturn {
  const [result, setResult] = useState<AnalysisResult | null>(null);
  const [isAnalyzing, setIsAnalyzing] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const analyze = useCallback(async (
    filePath: string,
    options: AnalyzeOptions = { mode: "standard", removeVocals: false }
  ) => {
    setIsAnalyzing(true);
    setError(null);
    try {
      const data = await analyzeAudio(filePath, options);
      setResult(data);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Analysis failed");
    } finally {
      setIsAnalyzing(false);
    }
  }, []);

  const reset = useCallback(() => {
    setResult(null);
    setError(null);
  }, []);

  return { result, isAnalyzing, error, analyze, reset };
}
