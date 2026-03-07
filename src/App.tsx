import { useState, useCallback, useEffect, useRef } from "react";
import { open } from "@tauri-apps/plugin-dialog";
import { readTextFile } from "@tauri-apps/plugin-fs";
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
  type ChordSegment,
  type LyricsSegment,
} from "./lib/api";
import {
  parseLyricsFile,
  extractTitleArtist,
  isChordLyricsFormat,
  parseChordLyricsFormat,
  parsedToDisplayBlocks,
  alignGroundTruthToAudio,
  flattenGroundTruthChords,
  type DisplayBlockInput,
  type ParsedChordLyricsResult,
} from "./lib/lyricsParser";

function App() {
  const [filePath, setFilePath] = useState<string | null>(null);
  const [showDegree, setShowDegree] = useState(false);
  const [showLyrics, setShowLyrics] = useState(false);
  const [backendReady, setBackendReady] = useState(false);
  const [analysisMode, setAnalysisMode] = useState<AnalysisMode>("standard");
  const [removeVocals, setRemoveVocals] = useState(false);
  const [showScale, setShowScale] = useState(true);
  const [a4Freq, setA4Freq] = useState<number | undefined>(undefined);
  const [editedChords, setEditedChords] = useState<ChordSegment[]>([]);

  const [lyrics, setLyrics] = useState<LyricsSegment[]>([]);
  const [displayBlocksInput, setDisplayBlocksInput] = useState<DisplayBlockInput[] | null>(null);
  const [lyricsLoading, setLyricsLoading] = useState(false);
  const [lyricsError, setLyricsError] = useState<string | null>(null);
  const [importedTitle, setImportedTitle] = useState<string | undefined>(undefined);
  const [importedArtist, setImportedArtist] = useState<string | undefined>(undefined);
  const lyricsImportedRef = useRef(false);
  const parsedChordLyricsRef = useRef<ParsedChordLyricsResult | null>(null);

  const { result, isAnalyzing, error, analyze, cancelAnalysis } = useAnalysis();
  const player = useAudioPlayer();

  useEffect(() => {
    if (result?.chords) {
      setEditedChords(result.chords);
    }
  }, [result?.chords]);

  useEffect(() => {
    const parsed = parsedChordLyricsRef.current;
    if (
      parsed &&
      result?.chords &&
      result.chords.length > 0
    ) {
      const duration = result.duration ?? player.duration ?? 300;
      const aligned = alignGroundTruthToAudio(parsed, result.chords, duration);
      setDisplayBlocksInput(aligned);
    }
  }, [result?.chords, result?.duration, player.duration]);

  const handleChordUpdate = useCallback(
    (index: number, newChord: string) => {
      setEditedChords((prev) => {
        const next = [...prev];
        if (index >= 0 && index < next.length) {
          next[index] = { ...next[index], chord: newChord };
        }
        return next;
      });
    },
    [],
  );

  const handleImportLyrics = useCallback(async () => {
    const selected = await open({
      multiple: false,
      filters: [
        { name: "Lyrics", extensions: ["lrc", "txt", "srt"] },
      ],
    });
    if (!selected) return;
    lyricsImportedRef.current = true;
    try {
      const content = await readTextFile(selected as string);
      const filename = (selected as string).split("/").pop() ?? "lyrics.txt";
      const dur = player.duration || result?.duration || 300;

      if (isChordLyricsFormat(content)) {
        const parsed = parseChordLyricsFormat(content, dur);
        if (parsed) {
          parsedChordLyricsRef.current = parsed;
          setImportedTitle(parsed.title);
          setImportedArtist(parsed.artist);
          const chords = result?.chords;
          const blocks =
            chords && chords.length > 0
              ? alignGroundTruthToAudio(parsed, chords, dur)
              : parsedToDisplayBlocks(parsed, dur);
          setDisplayBlocksInput(blocks);
          setLyrics([]);
          setLyricsError(null);
          setLyricsLoading(false);
          if (filePath) {
            const groundTruth = flattenGroundTruthChords(parsed);
            if (groundTruth.length > 0) {
              analyze(filePath, {
                mode: analysisMode,
                removeVocals,
                a4Freq,
                groundTruth,
              });
            }
          }
        }
      } else {
        parsedChordLyricsRef.current = null;
        const parsed = parseLyricsFile(content, filename, dur);
        if (parsed.length > 0) {
          setDisplayBlocksInput(null);
          let segments = parsed;
          const first = parsed[0]?.text;
          if (first) {
            const meta = extractTitleArtist(first);
            if (meta) {
              setImportedTitle(meta.title);
              setImportedArtist(meta.artist);
              segments = parsed.slice(1);
            } else {
              setImportedTitle(undefined);
              setImportedArtist(undefined);
            }
          }
          setLyrics(segments.length > 0 ? segments : parsed);
          setLyricsError(null);
          setLyricsLoading(false);
        }
      }
    } catch (e) {
      console.error("Lyrics import failed:", e);
    }
  }, [
    player.duration,
    result?.duration,
    result?.chords,
    filePath,
    analyze,
    analysisMode,
    removeVocals,
    a4Freq,
  ]);

  const handleLyricsUpdate = useCallback(
    (index: number, newText: string) => {
      setLyrics((prev) => {
        const next = [...prev];
        if (index >= 0 && index < next.length) {
          next[index] = { ...next[index], text: newText };
        }
        return next;
      });
    },
    [],
  );

  const handleDisplayBlocksUpdate = useCallback((blocks: DisplayBlockInput[]) => {
    setDisplayBlocksInput(blocks);
  }, []);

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
    setLyricsError(null);
    try {
      const result = await transcribeLyrics(path);
      if (!lyricsImportedRef.current) {
        setLyrics(result.segments);
      }
    } catch (e) {
      const msg = e instanceof Error ? e.message : String(e);
      console.error("Lyrics transcription failed:", msg);
      if (!lyricsImportedRef.current) {
        setLyricsError(msg);
        setLyrics([]);
      }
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
      lyricsImportedRef.current = false;
      parsedChordLyricsRef.current = null;
      setImportedTitle(undefined);
      setImportedArtist(undefined);
      setLyrics([]);
      setDisplayBlocksInput(null);
      setLyricsError(null);
      analyze(path, { mode: analysisMode, removeVocals, a4Freq });
    }
  }, [analyze, analysisMode, removeVocals, a4Freq]);

  useEffect(() => {
    const hasImportedLyrics = lyrics.length > 0 || (displayBlocksInput?.length ?? 0) > 0;
    if (
      showLyrics &&
      filePath &&
      !hasImportedLyrics &&
      !lyricsLoading &&
      !lyricsError &&
      !lyricsImportedRef.current
    ) {
      handleFetchLyrics(filePath);
    }
  }, [showLyrics, filePath, lyrics.length, displayBlocksInput?.length, lyricsLoading, lyricsError, handleFetchLyrics]);

  return (
    <div
      className="flex flex-col h-screen"
      style={{ padding: "16px", gap: "12px" }}
    >
      {/* Header */}
      <header
        className="flex items-center justify-between border border-[var(--color-border)] bg-[var(--color-surface)] rounded-lg"
        style={{ padding: "12px 20px" }}
      >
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
          <label className="flex items-center gap-1.5 text-sm text-[var(--color-text-muted)]">
            <span>A4</span>
            <input
              type="number"
              min={400}
              max={480}
              step={1}
              placeholder="auto"
              value={a4Freq ?? ""}
              onChange={(e) => {
                const v = e.target.value;
                setA4Freq(v === "" ? undefined : Number(v));
              }}
              className="w-16 text-sm bg-[var(--color-bg)] border border-[var(--color-border)] rounded px-1.5 py-1 text-[var(--color-text)] text-center"
            />
            <span className="text-xs">Hz</span>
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
          {isAnalyzing && (
            <button
              onClick={cancelAnalysis}
              className="px-3 py-1.5 text-sm font-medium rounded-md border border-red-500/50 text-red-400 hover:bg-red-500/10 transition-colors"
            >
              分析停止
            </button>
          )}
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
      <div className="flex flex-col flex-1 overflow-hidden" style={{ gap: "12px" }}>
        {/* Audio player */}
        <AudioPlayer
          rawFilePath={filePath}
          isPlaying={player.isPlaying}
          currentTime={player.currentTime}
          duration={player.duration}
          volume={player.volume}
          isReady={player.isReady}
          isLoading={player.isLoading}
          playerError={player.error}
          onInit={player.initWaveSurfer}
          onToggle={player.toggle}
          onVolumeChange={player.setVolume}
        />

        {/* Info bar */}
        <InfoBar
          tempo={result?.tempo ?? null}
          songKey={result?.key ?? null}
          mode={result?.mode ?? null}
          chordCount={editedChords.length}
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
          chords={editedChords}
          currentTime={player.currentTime}
          duration={player.duration || result?.duration || 1}
          onSeek={player.seek}
        />

        {/* Scale panel */}
        {showScale && (
          <ScalePanel
            chords={editedChords}
            currentTime={player.currentTime}
            songKey={result?.key ?? "C"}
            mode={result?.mode ?? "major"}
          />
        )}

        {/* Bottom section: Chord grid + Lyrics */}
        <div className="flex flex-1 overflow-hidden min-h-0" style={{ gap: "12px" }}>
          <div className={`flex flex-col ${showLyrics ? "w-2/3" : "w-full"} min-h-0`}>
            <ChordGrid
              chords={editedChords}
              currentTime={player.currentTime}
              songKey={result?.key ?? "C"}
              mode={result?.mode ?? "major"}
              showDegree={showDegree}
              tempo={result?.tempo ?? 120}
              onSeek={player.seek}
              onChordUpdate={handleChordUpdate}
            />
          </div>
          {showLyrics && (
            <div className="flex flex-col w-1/3 min-h-0">
              <LyricsPanel
                lyrics={lyrics}
                chords={editedChords}
                displayBlocksInput={displayBlocksInput}
                currentTime={player.currentTime}
                isLoading={lyricsLoading}
                lyricsError={lyricsError}
                onSeek={player.seek}
                onImportLyrics={handleImportLyrics}
                onLyricsUpdate={handleLyricsUpdate}
                onDisplayBlocksUpdate={handleDisplayBlocksUpdate}
                songTitle={importedTitle ?? (filePath ? filePath.split("/").pop()?.split("\\").pop()?.replace(/\.[^.]+$/, "") : undefined)}
                artist={importedArtist}
              />
            </div>
          )}
        </div>
      </div>
    </div>
  );
}

export default App;
