interface InfoBarProps {
  tempo: number | null;
  songKey: string | null;
  mode: string | null;
  chordCount: number;
  isAnalyzing: boolean;
}

export function InfoBar({ tempo, songKey, mode, chordCount, isAnalyzing }: InfoBarProps) {
  if (isAnalyzing) {
    return (
      <div className="flex items-center gap-2 rounded-lg bg-[var(--color-surface)] border border-[var(--color-border)] px-4 py-2">
        <div className="w-4 h-4 border-2 border-[var(--color-accent)] border-t-transparent rounded-full animate-spin" />
        <span className="text-sm text-[var(--color-text-muted)]">解析中...</span>
      </div>
    );
  }

  if (!songKey) return null;

  const modeLabel = mode === "major" ? "メジャー" : "マイナー";

  return (
    <div className="flex items-center gap-6 rounded-lg bg-[var(--color-surface)] border border-[var(--color-border)] px-4 py-2">
      <div className="flex items-center gap-2">
        <span className="text-xs text-[var(--color-text-muted)]">キー</span>
        <span className="text-sm font-bold text-[var(--color-accent)]">
          {songKey} {modeLabel}
        </span>
      </div>
      <div className="flex items-center gap-2">
        <span className="text-xs text-[var(--color-text-muted)]">テンポ</span>
        <span className="text-sm font-bold text-[var(--color-warning)]">
          {tempo} BPM
        </span>
      </div>
      <div className="flex items-center gap-2">
        <span className="text-xs text-[var(--color-text-muted)]">コード数</span>
        <span className="text-sm font-bold">{chordCount}</span>
      </div>
    </div>
  );
}
