import { useRef, useEffect } from "react";
import { formatTime } from "../lib/chordUtils";

interface AudioPlayerProps {
  rawFilePath: string | null;
  isPlaying: boolean;
  currentTime: number;
  duration: number;
  volume: number;
  isReady: boolean;
  isLoading: boolean;
  playerError: string | null;
  onInit: (container: HTMLElement, rawFilePath: string) => void;
  onToggle: () => void;
  onVolumeChange: (volume: number) => void;
}

export function AudioPlayer({
  rawFilePath,
  isPlaying,
  currentTime,
  duration,
  volume,
  isReady,
  isLoading,
  playerError,
  onInit,
  onToggle,
  onVolumeChange,
}: AudioPlayerProps) {
  const containerRef = useRef<HTMLDivElement>(null);
  const initializedRef = useRef<string | null>(null);

  useEffect(() => {
    if (rawFilePath && containerRef.current && initializedRef.current !== rawFilePath) {
      initializedRef.current = rawFilePath;
      onInit(containerRef.current, rawFilePath);
    }
  }, [rawFilePath, onInit]);

  return (
    <div className="flex flex-col gap-3 rounded-lg bg-[var(--color-surface)] p-4 border border-[var(--color-border)]">
      <div ref={containerRef} className="w-full min-h-[80px] rounded" />

      <div className="flex items-center gap-4">
        <button
          onClick={onToggle}
          disabled={!isReady || isLoading}
          className="flex items-center justify-center w-10 h-10 rounded-full bg-[var(--color-accent)] hover:bg-[var(--color-accent-hover)] disabled:opacity-40 disabled:cursor-not-allowed transition-colors"
        >
          {isLoading ? (
            <div className="w-4 h-4 border-2 border-white border-t-transparent rounded-full animate-spin" />
          ) : isPlaying ? (
            <svg width="16" height="16" viewBox="0 0 16 16" fill="white">
              <rect x="3" y="2" width="4" height="12" rx="1" />
              <rect x="9" y="2" width="4" height="12" rx="1" />
            </svg>
          ) : (
            <svg width="16" height="16" viewBox="0 0 16 16" fill="white">
              <path d="M4 2L14 8L4 14V2Z" />
            </svg>
          )}
        </button>

        <div className="flex items-center gap-2 text-sm text-[var(--color-text-muted)] font-mono">
          <span>{formatTime(currentTime)}</span>
          <span>/</span>
          <span>{formatTime(duration)}</span>
        </div>

        {/* Volume control */}
        <div className="flex items-center gap-2">
          <button
            onClick={() => onVolumeChange(volume > 0 ? 0 : 0.8)}
            className="text-[var(--color-text-muted)] hover:text-[var(--color-text)] transition-colors"
            title={volume === 0 ? "ミュート解除" : "ミュート"}
          >
            {volume === 0 ? (
              <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
                <polygon points="11 5 6 9 2 9 2 15 6 15 11 19 11 5" />
                <line x1="23" y1="9" x2="17" y2="15" />
                <line x1="17" y1="9" x2="23" y2="15" />
              </svg>
            ) : volume < 0.5 ? (
              <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
                <polygon points="11 5 6 9 2 9 2 15 6 15 11 19 11 5" />
                <path d="M15.54 8.46a5 5 0 0 1 0 7.07" />
              </svg>
            ) : (
              <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
                <polygon points="11 5 6 9 2 9 2 15 6 15 11 19 11 5" />
                <path d="M15.54 8.46a5 5 0 0 1 0 7.07" />
                <path d="M19.07 4.93a10 10 0 0 1 0 14.14" />
              </svg>
            )}
          </button>
          <input
            type="range"
            min="0"
            max="1"
            step="0.01"
            value={volume}
            onChange={(e) => onVolumeChange(parseFloat(e.target.value))}
            className="w-20 h-1 accent-[var(--color-accent)] cursor-pointer"
          />
        </div>

        {isLoading && (
          <span className="text-sm text-[var(--color-text-muted)]">
            音声ファイルを読み込み中...
          </span>
        )}

        {playerError && (
          <span className="text-sm text-red-400 truncate max-w-[400px]">
            {playerError}
          </span>
        )}

        {!rawFilePath && !isLoading && (
          <span className="text-sm text-[var(--color-text-muted)]">
            音声ファイルを選択してください
          </span>
        )}
      </div>
    </div>
  );
}
