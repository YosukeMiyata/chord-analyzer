import { useState, useCallback, useEffect } from "react";
import { open } from "@tauri-apps/plugin-dialog";
import { AudioPlayer } from "./components/AudioPlayer";
import { Timeline } from "./components/Timeline";
import { ChordGrid } from "./components/ChordGrid";
import { InfoBar } from "./components/InfoBar";
import { LyricsPanel } from "./components/LyricsPanel";
import { ScalePanel } from "./components/ScalePanel";
import { useAnalysis } from "./hooks/useAnalysis";
import { useAudioPlayer } from "./hooks/useAudioPlayer";
import {
  checkBackendHealth,
  transcribeLyrics,
  type AnalysisMode,
  type LyricsSegment,
} from "./lib/api";

function App() {
  const [filePath, setFilePath] = useState<string | null>(null);
  const [showDegree, setShowDegree] = useState(false);
  const [showLyrics, setShowLyrics] = useState(false);
  const [backendReady, setBackendReady] = useState(false);
  const [analysisMode, setAnalysisMode] = useState<AnalysisMode>("standard");
  const [removeVocals, setRemoveVocals] = useState(false);
  const [showScale, setShowScale] = useState(true);

  const [lyrics, setLyrics] = useState<LyricsSegment[]>([]);
  const [lyricsLoading, setLyricsLoading] = useState(false);

  const { result, isAnalyzing, error, analyze } = useAnalysis();
  const player = useAudioPlayer();

  useEffect(() => {
    let cancelled = false;
    const poll = async () => {
      while (!cancelled) {
        const ok = await checkBackendHealth();
        if (ok && !cancelled) {
          setBackendReady(true);
          return;
        }
        await new Promise((r) => setTimeout(r, 1000));
      }
    };
    poll();
    return () => {
      cancelled = true;
    };
  }, []);

  const handleFetchLyrics = useCallback(async (path: string) => {
    setLyricsLoading(true);
    try {
      const result = await transcribeLyrics(path);
      setLyrics(result.segments);
    } catch {
      setLyrics([]);
    } finally {
      setLyricsLoading(false);
    }
  }, []);

  const handleOpenFile = useCallback(async () => {
    const selected = await open({
      multiple: false,
      filters: [
        {
          name: "Audio",
          extensions: ["wav", "mp3", "flac", "ogg", "m4a", "aac"],
        },
      ],
    });

    if (selected) {
      const path = selected as string;
      setFilePath(path);
      setLyrics([]);
      analyze(path, { mode: analysisMode, removeVocals });

      if (showLyrics) {
        handleFetchLyrics(path);
      }
    }
  }, [analyze, analysisMode, removeVocals, showLyrics, handleFetchLyrics]);

  useEffect(() => {
    if (showLyrics && filePath && lyrics.length === 0 && !lyricsLoading) {
      handleFetchLyrics(filePath);
    }
  }, [showLyrics, filePath, lyrics.length, lyricsLoading, handleFetchLyrics]);

  return (
    <div className="flex flex-col h-screen">
      {/* Header */}
      <header className="flex items-center justify-between px-6 py-3 border-b border-[var(--color-border)] bg-[var(--color-surface)]">
        <div className="flex items-center gap-3">
          <h1 className="text-lg font-bold tracking-tight">Chord Analyzer</h1>
          <span className="text-xs text-[var(--color-text-muted)] bg-[var(--color-bg)] px-2 py-0.5 rounded">
            v0.1.0
          </span>
          {filePath && (
            <span className="text-xs text-[var(--color-text-muted)] truncate max-w-[300px]">
              {filePath.split("/").pop()?.split("\\").pop()}
            </span>
          )}
        </div>

        <div className="flex items-center gap-3">
          <select
            value={analysisMode}
            onChange={(e) => setAnalysisMode(e.target.value as AnalysisMode)}
            className="text-sm bg-[var(--color-bg)] border border-[var(--color-border)] rounded px-2 py-1 text-[var(--color-text)]"
          >
            <option value="fast">高速</option>
            <option value="standard">標準</option>
            <option value="accurate">高精度</option>
          </select>
          <label className="flex items-center gap-2 text-sm text-[var(--color-text-muted)] cursor-pointer select-none">
            <input
              type="checkbox"
              checked={removeVocals}
              onChange={(e) => setRemoveVocals(e.target.checked)}
              className="rounded accent-[var(--color-accent)]"
            />
            ボーカル除去
          </label>
          <label className="flex items-center gap-2 text-sm text-[var(--color-text-muted)] cursor-pointer select-none">
            <input
              type="checkbox"
              checked={showLyrics}
              onChange={(e) => setShowLyrics(e.target.checked)}
              className="rounded accent-[var(--color-accent)]"
            />
            歌詞
          </label>
          <label className="flex items-center gap-2 text-sm text-[var(--color-text-muted)] cursor-pointer select-none">
            <input
              type="checkbox"
              checked={showScale}
              onChange={(e) => setShowScale(e.target.checked)}
              className="rounded accent-[var(--color-accent)]"
            />
            スケール
          </label>
          <label className="flex items-center gap-2 text-sm text-[var(--color-text-muted)] cursor-pointer select-none">
            <input
              type="checkbox"
              checked={showDegree}
              onChange={(e) => setShowDegree(e.target.checked)}
              className="rounded accent-[var(--color-accent)]"
            />
            ディグリー
          </label>
          <div className="flex items-center gap-2">
            <span
              className={`w-2 h-2 rounded-full ${backendReady ? "bg-green-500" : "bg-red-500 animate-pulse"}`}
              title={
                backendReady ? "Backend connected" : "Backend not connected"
              }
            />
            <span className="text-xs text-[var(--color-text-muted)]">
              {backendReady ? "接続済み" : "バックエンド未接続"}
            </span>
          </div>
          <button
            onClick={handleOpenFile}
            disabled={isAnalyzing || !backendReady}
            className="px-4 py-1.5 text-sm font-medium rounded-md bg-[var(--color-accent)] hover:bg-[var(--color-accent-hover)] disabled:opacity-50 disabled:cursor-not-allowed transition-colors text-white"
          >
            ファイルを開く
          </button>
        </div>
      </header>

      {/* Main content */}
      <main className="flex flex-col flex-1 gap-3 p-4 overflow-hidden">
        {/* Audio player */}
        <AudioPlayer
          rawFilePath={filePath}
          isPlaying={player.isPlaying}
          currentTime={player.currentTime}
          duration={player.duration}
          isReady={player.isReady}
          isLoading={player.isLoading}
          playerError={player.error}
          onInit={player.initWaveSurfer}
          onToggle={player.toggle}
        />

        {/* Info bar */}
        <InfoBar
          tempo={result?.tempo ?? null}
          songKey={result?.key ?? null}
          mode={result?.mode ?? null}
          chordCount={result?.chords.length ?? 0}
          isAnalyzing={isAnalyzing}
        />

        {/* Error display */}
        {error && (
          <div className="px-4 py-2 rounded-lg bg-red-900/30 border border-red-700 text-red-300 text-sm">
            {error}
          </div>
        )}

        {/* Timeline */}
        <Timeline
          chords={result?.chords ?? []}
          currentTime={player.currentTime}
          duration={player.duration || result?.duration || 1}
          onSeek={player.seek}
        />

        {/* Scale panel */}
        {showScale && (
          <ScalePanel
            chords={result?.chords ?? []}
            currentTime={player.currentTime}
            songKey={result?.key ?? "C"}
            mode={result?.mode ?? "major"}
          />
        )}

        {/* Bottom section: Chord grid + Lyrics */}
        <div className="flex flex-1 gap-3 overflow-hidden min-h-0">
          <div className={showLyrics ? "w-2/3" : "w-full"}>
            <ChordGrid
              chords={result?.chords ?? []}
              currentTime={player.currentTime}
              songKey={result?.key ?? "C"}
              mode={result?.mode ?? "major"}
              showDegree={showDegree}
              onSeek={player.seek}
            />
          </div>
          {showLyrics && (
            <div className="w-1/3">
              <LyricsPanel
                lyrics={lyrics}
                chords={result?.chords ?? []}
                currentTime={player.currentTime}
                isLoading={lyricsLoading}
                onSeek={player.seek}
              />
            </div>
          )}
        </div>
      </main>
    </div>
  );
}

export default App;
