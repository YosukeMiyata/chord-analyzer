import { useState, useRef, useCallback, useEffect } from "react";
import WaveSurfer from "wavesurfer.js";
import { readFile } from "@tauri-apps/plugin-fs";

function getMimeType(path: string): string {
  const ext = path.split(".").pop()?.toLowerCase();
  const mimeMap: Record<string, string> = {
    mp3: "audio/mpeg",
    wav: "audio/wav",
    flac: "audio/flac",
    ogg: "audio/ogg",
    m4a: "audio/mp4",
    aac: "audio/aac",
  };
  return mimeMap[ext ?? ""] ?? "audio/mpeg";
}

interface UseAudioPlayerReturn {
  isPlaying: boolean;
  currentTime: number;
  duration: number;
  volume: number;
  isReady: boolean;
  isLoading: boolean;
  error: string | null;
  initWaveSurfer: (container: HTMLElement, rawFilePath: string) => void;
  toggle: () => void;
  seek: (time: number) => void;
  setVolume: (v: number) => void;
  destroy: () => void;
}

export function useAudioPlayer(): UseAudioPlayerReturn {
  const wsRef = useRef<WaveSurfer | null>(null);
  const blobUrlRef = useRef<string | null>(null);
  const volumeRef = useRef(0.8);
  const [isPlaying, setIsPlaying] = useState(false);
  const [currentTime, setCurrentTime] = useState(0);
  const [duration, setDuration] = useState(0);
  const [volume, setVolumeState] = useState(0.8);
  const [isReady, setIsReady] = useState(false);
  const [isLoading, setIsLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const destroy = useCallback(() => {
    if (wsRef.current) {
      wsRef.current.destroy();
      wsRef.current = null;
    }
    if (blobUrlRef.current) {
      URL.revokeObjectURL(blobUrlRef.current);
      blobUrlRef.current = null;
    }
    setIsPlaying(false);
    setCurrentTime(0);
    setDuration(0);
    setIsReady(false);
    setIsLoading(false);
    setError(null);
  }, []);

  const initWaveSurfer = useCallback(
    (container: HTMLElement, rawFilePath: string) => {
      destroy();
      setIsLoading(true);
      setError(null);

      (async () => {
        try {
          const data = await readFile(rawFilePath);
          const mime = getMimeType(rawFilePath);
          const blob = new Blob([data], { type: mime });
          const blobUrl = URL.createObjectURL(blob);
          blobUrlRef.current = blobUrl;

          const ws = WaveSurfer.create({
            container,
            waveColor: "#4b5563",
            progressColor: "#6366f1",
            cursorColor: "#f59e0b",
            cursorWidth: 2,
            height: 80,
            barWidth: 2,
            barGap: 1,
            barRadius: 2,
            normalize: true,
            url: blobUrl,
          });

          ws.setVolume(volumeRef.current);

          ws.on("ready", () => {
            setDuration(ws.getDuration());
            setIsReady(true);
            setIsLoading(false);
          });

          ws.on("error", (err: Error) => {
            console.error("WaveSurfer error:", err);
            setError(`音声の読み込みに失敗しました: ${err.message}`);
            setIsLoading(false);
          });

          ws.on("timeupdate", (time: number) => setCurrentTime(time));
          ws.on("play", () => setIsPlaying(true));
          ws.on("pause", () => setIsPlaying(false));
          ws.on("finish", () => setIsPlaying(false));

          wsRef.current = ws;
        } catch (e) {
          const msg = e instanceof Error ? e.message : String(e);
          console.error("Failed to load audio file:", msg);
          setError(`ファイルの読み込みに失敗しました: ${msg}`);
          setIsLoading(false);
        }
      })();
    },
    [destroy]
  );

  const toggle = useCallback(() => wsRef.current?.playPause(), []);

  const seek = useCallback((time: number) => {
    if (wsRef.current) {
      const dur = wsRef.current.getDuration();
      if (dur > 0) wsRef.current.seekTo(time / dur);
    }
  }, []);

  const setVolume = useCallback((v: number) => {
    const clamped = Math.max(0, Math.min(1, v));
    volumeRef.current = clamped;
    setVolumeState(clamped);
    wsRef.current?.setVolume(clamped);
  }, []);

  useEffect(() => {
    return () => { destroy(); };
  }, [destroy]);

  return {
    isPlaying,
    currentTime,
    duration,
    volume,
    isReady,
    isLoading,
    error,
    initWaveSurfer,
    toggle,
    seek,
    setVolume,
    destroy,
  };
}
